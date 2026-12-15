"""Isolate TT AdamW on one actual CPU backward pass, pinned binary32 input."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

import torch

import mojo_update as cell
from g3_gradient import load_gradient, words

INPUT_SHA = "bad07c9dd650c07905455f9e2e359db85e8df867d816f10359dc257f8b997792"
REF_SHA = "d3701bbe3df90b58ff1fa65525562310a33087850ff2ef4c7a55ab409696cdf0"
N = 199976
PADDED = 196 * 1024
HERE = Path(__file__).resolve().parent


def blob(*values):
    return (
        torch.stack([v.flatten() for v in values], dim=1).contiguous().numpy().tobytes()
    )


def control(w, g):
    zero = torch.zeros_like(w)
    return cell.update(
        (w, zero, zero, g),
        cell.coefficients(1),
        cell.fused,
        cell.rounded_root,
        torch.div,
    )


def certify(path, softfloat):
    w, g, spans = load_gradient()
    data = blob(w, g)
    out = subprocess.run(
        [
            "bash",
            str(HERE.parent / "p150-kernels/build_reference.sh"),
            str(softfloat),
            "mojo-adamw",
            "g3",
        ],
        input=data,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    outputs = control(w, g)
    if out != blob(*outputs.values()):
        raise ValueError("control differs from SoftFloat")
    if (
        hashlib.sha256(data).hexdigest() != INPUT_SHA
        or hashlib.sha256(out).hexdigest() != REF_SHA
    ):
        raise ValueError("CPU build differs from fixed input, use saved fixture")
    with path.open("xb") as f:
        f.write(data)
    print("INPUT", hashlib.sha256(data).hexdigest(), len(spans), N)
    print("ORACLE", hashlib.sha256(out).hexdigest(), len(outputs), PADDED)


def compare(label, values, ref, spans):
    if set(values) != set(ref):
        raise ValueError("field set")
    matches = True
    for key, x in values.items():
        if x.shape != (PADDED,) or ref[key].shape != (PADDED,):
            raise ValueError(key)
        same, first = words(x.flatten()[:N], ref[key].flatten()[:N])
        matches = matches and bool(same.all())
        perfect = 0
        for name, start, end in spans:
            hit = int(same[start:end].sum())
            perfect += hit == end - start
            if key in {"m", "v", "w"}:
                print("PARAM", label, key, name, start, end, hit, end - start)
            elif hit != end - start:
                print("DIFF", label, key, name, hit, end - start)
        print("FIELD", label, key, int(same.sum()), N, perfect, 21, first, flush=True)

    if (
        label in ("tt_vs_softfloat", "host_sqrt_vs_torch", "aligned_vs_corrected_cpu")
        and not matches
    ):
        raise ValueError(label + " regression")
    return matches


def bridge_root(v, spans):
    # Match the CPU tensor lengths. Only this operation is on the host.
    return torch.nn.functional.pad(
        torch.cat([v[i:j].sqrt() for _, i, j in spans]), (0, PADDED - N)
    )


def first_moments(tg):
    # Initial moments are zero. Coefficients use the host scalar convention.
    return tg * 0.1, (tg * 0.01) * tg


def finish_first(tt, put, tw, m, r):
    denominator = cell.quotient(tt, r, put(torch.tensor(0.1))) + 1e-6
    updated = tw * (1.0 - 0.0005 * 0.01) + cell.quotient(tt, m * (-0.005), denominator)
    return denominator, updated


def run(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != INPUT_SHA:
        raise ValueError("wrong G3 first-layer input")
    w, g = (
        torch.frombuffer(bytearray(data), dtype=torch.float32)
        .reshape(PADDED, 2)
        .T.contiguous()
    )
    layout_w, local_g, spans = load_gradient()
    compare("cpu_builds", {"grad": local_g}, {"grad": g}, spans)
    if not words(layout_w, w)[0].all() or g[N:].count_nonzero():
        raise ValueError("unexpected layout")
    ref = control(w, g)
    if hashlib.sha256(blob(*ref.values())).hexdigest() != REF_SHA:
        raise ValueError("CPU control differs from SoftFloat")
    print("VERIFIED", INPUT_SHA, REF_SHA, flush=True)
    if (
        not os.getenv("TT_METAL_SIMULATOR", "").endswith("/libttsim_bh.so")
        or os.getenv("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise ValueError("1chip only")
    import ttnn as tt

    device = tt.open_device(device_id=0)
    try:

        def put(x):
            t = x.expand(PADDED).contiguous().reshape(1, 1, 448, 448)
            return tt.from_torch(
                t, dtype=tt.float32, layout=tt.TILE_LAYOUT, device=device
            )

        def sqrt(x):
            zero = tt.eq(x, 0.0)
            return tt.where(zero, x, cell.root(tt, tt.where(zero, 1.0, x)))

        tw, tg = put(w), put(g)
        z = put(torch.tensor(0.0))
        co = tuple(map(put, cell.coefficients(1)))
        for name, device_x, cpu_x in (("weight", tw, w), ("grad", tg, g)):
            if not words(tt.to_torch(device_x).flatten(), cpu_x)[0].all():
                raise ValueError("transfer " + name)
        actual = cell.update(
            (tw, z, z, tg),
            co,
            cell.compensated_mac,
            sqrt,
            lambda x, y: cell.quotient(tt, x, y),
        )
        got = {k: tt.to_torch(x).flatten().clone() for k, x in actual.items()}
        print("STEP common", flush=True)
        m, v = first_moments(tg)
        r = sqrt(v)
        den, result = finish_first(tt, put, tw, m, r)
        aligned = {
            k: tt.to_torch(x).flatten().clone()
            for k, x in (("m", m), ("v", v), ("w", result), ("sqrt", r), ("denom", den))
        }
        # Produce the root solely from the live TT moment before running torch.optim.
        host_v = tt.to_torch(v).flatten()
        hybrid_root = bridge_root(host_v, spans)
        den2, result2 = finish_first(tt, put, tw, m, put(hybrid_root))
        hybrid = {
            "m": aligned["m"],
            "v": aligned["v"],
            "w": tt.to_torch(result2).flatten().clone(),
            "sqrt": hybrid_root,
            "denom": tt.to_torch(den2).flatten().clone(),
        }
    finally:
        tt.close_device(device)
    compare("tt_vs_softfloat", got, ref, spans)
    params = [torch.nn.Parameter(w[i:j].clone()) for _, i, j in spans]
    for p, (_, i, j) in zip(params, spans, strict=True):
        p.grad = g[i:j].clone()
    opt = torch.optim.AdamW(
        params,
        lr=5e-4,
        betas=(0.9, 0.99),
        eps=1e-6,
        weight_decay=0.01,
        foreach=False,
        fused=False,
    )
    opt.step()
    if any(opt.state[p]["step"].item() != 1 for p in params):
        raise ValueError("CPU optimizer step")

    def join(items):
        return torch.nn.functional.pad(torch.cat(items), (0, PADDED - N))

    cpu = {
        "m": join([opt.state[p]["exp_avg"] for p in params]),
        "v": join([opt.state[p]["exp_avg_sq"] for p in params]),
        "w": join([p.detach() for p in params]),
    }
    compare("tt_vs_torch", {k: got[k] for k in cpu}, cpu, spans)
    roots = join([opt.state[p]["exp_avg_sq"].sqrt() for p in params])
    cpu.update(sqrt=roots, denom=roots / 0.1 + 1e-6)
    compare("aligned_vs_torch", aligned, cpu, spans)
    compare("host_sqrt_vs_torch", hybrid, cpu, spans)
    r = cell.rounded_root(cpu["v"])
    den = r / 0.1 + 1e-6
    compare(
        "aligned_vs_corrected_cpu",
        {"sqrt": aligned["sqrt"], "denom": aligned["denom"], "w": aligned["w"]},
        {
            "sqrt": r,
            "denom": den,
            "w": w * (1.0 - 0.0005 * 0.01) + (cpu["m"] * (-0.005)) / den,
        },
        spans,
    )
    denom = cpu["denom"]
    m = cpu["m"]
    decayed = w * (1.0 - 0.0005 * 0.01)
    for key, value, ref_key in (
        ("v_alt", g * g * 0.01, "v"),
        ("scaled_recip", roots * 10.0 + 1e-6, "denom"),
        ("rounded", r, "sqrt"),
        ("mul_div", decayed + (m * (-0.005)) / denom, "w"),
        ("div_mul", decayed + (m / denom) * (-0.005), "w"),
        ("rounded_w", decayed + (m * (-0.005)) / den, "w"),
    ):
        compare("cpu_probe", {key: value}, {key: cpu[ref_key]}, spans)
    print("DONE G3 update", N, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--softfloat", type=Path)
    args = parser.parse_args()
    if args.softfloat:
        certify(args.file, args.softfloat)
    else:
        run(args.file)
