# Adapted from Mojolearn src/training/checks/optimizer.mojo, Copyright 2026 Andrew Hendel.
# Apache-2.0. See mojolearn-LICENSE and mojolearn-NOTICE.
# Changes: fixed FP32 synthetic tiles, TT-NN and CPU controls, no subnormal cases.
"""Probe independent AdamW cells and a changing 100-step gradient sequence."""

import argparse
import hashlib
import os
import struct
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p150-kernels"))
from fp32_refine import compensated_mac, quotient, root
from mojo_exp import FMA, encode

SHAPE = (1, 1, 32, 32)


def f(x):
    return torch.tensor(x, dtype=torch.float32)


def power(x, t):
    y = f(1)
    while t:
        if t & 1:
            y = y * x
        x = x * x
        t >>= 1
    return y


def rounded_root(x):
    # CPU vector sqrt on the WSL host can differ by one ulp. Use FP64
    # intermediates, then validate these particular fixtures via SoftFloat.
    return x.double().sqrt().float()


def coefficients(t):
    a, b, lr = f(0.9), f(0.99), f(0.0005)
    return (
        a,
        b,
        1 - a,
        1 - b,
        lr / (1 - power(a, t)),
        rounded_root(1 - power(b, t)),
        1 - lr * f(0.01),
        f(1e-6),
    )


def inputs(t):
    if t not in (1, 51):
        raise ValueError("unsupported step")
    i = torch.arange(1024, dtype=torch.float32).reshape(SHAPE)
    w = (i - 512) / 1024
    g = ((i * 157 + 512) % 1025 - 512) / 512
    g.flatten()[0] = 1
    g.flatten()[1] = 0
    m = (i - 510) / 2048 if t == 51 else torch.zeros_like(i)
    v = (i + 1) / 16384 if t == 51 else torch.zeros_like(i)
    return w, m, v, g


def fused(a, b, c):
    return torch.tensor(
        [
            FMA(a.item(), x, y)
            for x, y in zip(b.flatten().tolist(), c.flatten().tolist())
        ],
        dtype=torch.float32,
    ).reshape(b.shape)


def update(state, co, mac, sqrt, div):
    w, m, v, g = state
    a, b, c, d, step, bc, decay, eps = co
    m = mac(c, g, a * m)
    v = mac(d, g * g, b * v)
    s = sqrt(v)
    sd = div(s, bc)
    denom = sd + eps
    q = div(m, denom)
    return {
        "m": m,
        "v": v,
        "sqrt": s,
        "scaled": sd,
        "denom": denom,
        "q": q,
        "w": mac(step * (-1.0), q, w * decay),
        "zero_w": mac(step * (-1.0), q, w * w * 0.0),
    }


def evidence(state, co, ref):
    words = [encode(v) for v in co]
    for row in zip(
        *(v.flatten().tolist() for v in (*state, *ref.values())), strict=True
    ):
        words.extend(map(encode, row))
    return bytes.fromhex("".join(words))


CERTIFIED = {
    1: "33535d91c2fd88e2630329aba677a23308464e79da0be4907f1044bd8ff318f9",
    51: "479b5f650cc4ea55a97e63d4877c6fd39cc2d8765f4c58740923dd373325e1aa",
}


def certify(source):
    cmd = Path(__file__).resolve().parents[1] / "p150-kernels/build_reference.sh"
    raw = subprocess.check_output(
        ["bash", str(cmd), str(source), "mojo-adamw"], text=True
    )
    data = bytes.fromhex(raw)
    for t in (1, 51):
        state, co = inputs(t), coefficients(t)
        ref = update(state, co, fused, rounded_root, torch.div)
        payload = evidence(state, co, ref)
        if len(payload) != 4 * (8 + 12 * 1024) or data[: len(payload)] != payload:
            raise ValueError(f"SoftFloat mismatch at step {t}")
        data = data[len(payload) :]
        if hashlib.sha256(payload).hexdigest() != CERTIFIED[t]:
            raise ValueError("unexpected fixture revision")
        print("CERTIFIED", t, CERTIFIED[t])
    if data:
        raise ValueError("unexpected trailing data")
    seq = bytes.fromhex(
        subprocess.check_output(
            ["bash", str(cmd), str(source), "mojo-adamw", "sequence"], text=True
        )
    )
    n = 4 * (8 + 12 * 1024)
    if (
        len(seq) != 100 * n
        or [hashlib.sha256(seq[i : i + n]).hexdigest() for i in range(0, len(seq), n)]
        != fingerprints()
    ):
        raise ValueError("sequential SoftFloat mismatch")
    print(
        "CERTIFIED sequence",
        sum(1 for _ in sequence()),
        hashlib.sha256(seq).hexdigest(),
    )


def compare(t, label, out, ref):
    if out.keys() != ref.keys():
        raise ValueError("missing outputs")
    matches = True
    for k, y in ref.items():
        x = out[k]
        for a in (x, y):
            if (
                a.shape != SHAPE
                or a.dtype != torch.float32
                or not torch.isfinite(a).all()
            ):
                raise ValueError(k)
        diff = (
            (x.contiguous().view(torch.int32) != y.contiguous().view(torch.int32))
            .flatten()
            .nonzero()
            .flatten()
        )
        first = "-"
        if len(diff):
            matches = False
            i = diff[0].item()
            first = f"{i} {encode(x.flatten()[i])} vs {encode(y.flatten()[i])}"
        print("CELL", t, label, k, 1024 - len(diff), 1024, first, flush=True)

    return matches


def fingerprints():
    raw = (
        Path(__file__).with_name("sequence.sha256").read_bytes().replace(b"\r\n", b"\n")
    )
    if (
        hashlib.sha256(raw).hexdigest()
        != "ad3798d8e623c3b20a6885010ddbe1ee26ae36a273088bb5e1e831c465f500fd"
    ):
        raise ValueError("SoftFloat sequence changed")
    return raw.decode("ascii").splitlines()


def sequence():
    w, m, v, g = inputs(1)
    for t, expected in enumerate(fingerprints(), 1):
        state = (w, m, v, g.roll(7 * (t - 1)))
        co = coefficients(t)
        ref = update(state, co, fused, rounded_root, torch.div)
        if hashlib.sha256(evidence(state, co, ref)).hexdigest() != expected:
            raise ValueError(f"CPU sequence control differs from SoftFloat at {t}")
        yield t, state, co, ref
        w, m, v = ref["w"], ref["m"], ref["v"]


HEADER = b"p150-AdamW-v1 FP32BE w,m,v 1024 done=50 next=51\n"


def checkpoint(tiles):
    return HEADER + b"".join(
        struct.pack(">1024f", *v.flatten().tolist()) for v in tiles
    )


def restore(data, expected):
    if data != checkpoint(expected):
        raise ValueError("invalid state or cursor at step 50")
    return tuple(
        torch.tensor(row, dtype=torch.float32).reshape(SHAPE)
        for row in struct.iter_unpack(">1024f", data[len(HEADER) :])
    )


def simulate(sequential=False, save=None, resume=None):
    if (
        not os.getenv("TT_METAL_SIMULATOR", "").endswith("/libttsim_bh.so")
        or os.getenv("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise RuntimeError("1-chip simulator only")
    import ttnn as tt

    device = tt.open_device(device_id=0)

    def put(x):
        return tt.from_torch(
            x.expand(SHAPE).contiguous(),
            dtype=tt.float32,
            layout=tt.TILE_LAYOUT,
            device=device,
        )

    def read(out):
        return {k: tt.to_torch(x) for k, x in out.items()}

    def safe_root(x, twice):
        # The correction takes a reciprocal. Never feed it a zero.
        zero = tt.eq(x, 0.0)
        a = tt.where(zero, 1.0, x)
        r = root(tt, a)
        if twice:
            r = r + compensated_mac(-1.0 * r, r, a) * (tt.reciprocal(r) * 0.5)
        return tt.where(zero, x, r)

    def divide(x, y, twice):
        q = quotient(tt, x, y)
        if twice:
            q = q + compensated_mac(-1.0 * q, y, x) * tt.reciprocal(y)
        return q

    try:
        if sequential:
            for t, state, co, ref in sequence():
                if resume and t <= 50:
                    continue
                if t == 1:
                    w, m, v = map(put, state[:3])
                elif resume and t == 51:
                    data = resume.read_bytes()
                    w, m, v = map(put, restore(data, state[:3]))
                    if checkpoint([tt.to_torch(u) for u in (w, m, v)]) != data:
                        raise ValueError("restore transfer")
                    print("RESTORE", hashlib.sha256(data).hexdigest(), flush=True)
                tiles = (w, m, v, put(state[3]))
                out = update(
                    tiles,
                    tuple(map(put, co)),
                    compensated_mac,
                    lambda x: safe_root(x, False),
                    lambda x, y: divide(x, y, False),
                )
                actual = read(out)
                if not compare(t, "resume" if resume else "sequence", actual, ref):
                    raise ValueError(f"sequence mismatch at {t}")
                w, m, v = out["w"], out["m"], out["v"]
                if save and t == 50:
                    data = checkpoint([actual[k] for k in ("w", "m", "v")])
                    with save.open("xb") as io:
                        io.write(data)
                    print("SAVE", hashlib.sha256(data).hexdigest(), flush=True)
                    return
            print("DONE", "resume" if resume else "sequence", t)
            return
        for t in (1, 51):
            state = inputs(t)
            co = coefficients(t)
            ref = update(state, co, fused, rounded_root, torch.div)
            digest = hashlib.sha256(evidence(state, co, ref)).hexdigest()
            if digest != CERTIFIED[t]:
                raise ValueError("CPU control differs from SoftFloat")
            print("REFERENCE", t, digest, flush=True)
            compare(
                t, "cpu_vector", update(state, co, fused, torch.sqrt, torch.div), ref
            )
            print("COEFF", t, *map(encode, co), flush=True)
            tiles = list(map(put, state))
            params = list(map(put, co))
            for x, y in zip(tiles + params, (*state, *co)):
                if not torch.equal(
                    tt.to_torch(x).contiguous().view(torch.int32),
                    y.expand(SHAPE).contiguous().view(torch.int32),
                ):
                    raise ValueError("transfer")
            w, m, v, g = tiles
            old = {"m": m * 0.9 + g * 0.1, "v": v * 0.99 + g * g * 0.01}
            compare(t, "old", read(old), {k: ref[k] for k in old})
            for tag, mac in [
                ("native", tt.mac),
                ("compensated", compensated_mac),
                ("twice", compensated_mac),
            ]:
                out = update(
                    tiles,
                    params,
                    mac,
                    lambda x, flag=tag == "twice": safe_root(x, flag),
                    lambda x, y, flag=tag == "twice": divide(x, y, flag),
                )
                if not compare(t, tag, read(out), ref) and tag == "compensated":
                    raise ValueError("compensated cell mismatch")
        print("DONE two independent cells")
    finally:
        tt.close_device(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sim", action="store_true")
    group.add_argument("--sequence", action="store_true")
    group.add_argument("--save", type=Path)
    group.add_argument("--resume", type=Path)
    group.add_argument("--softfloat", type=Path)
    args = parser.parse_args()
    if args.softfloat:
        certify(args.softfloat)
    elif args.sequence or args.save or args.resume:
        simulate(True, args.save, args.resume)
    elif args.sim:
        simulate()
    else:
        for t in (1, 51):
            print("COEFF", t, *map(encode, coefficients(t)))
