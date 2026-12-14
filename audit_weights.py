"""Recover the exact TT operand stream from archived FP32 parameters."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_live import FIELDS, HERE, check, digest, sha, spans, state_hash
from audit_packed import INITIAL, WEIGHTS, events, inputs

LIVE = [
    "exponent",
    "coefficients",
    "attention_norm.weight",
    "projection",
    "short.interp",
    "long.interp",
    "proj_out",
    "ffn_norm.weight",
    "feed_forward.w1.weight",
    "feed_forward.w2.weight",
    "feed_forward.w3.weight",
    "+ffn_norm.weight",
    "reverse",
    "+attention_norm.weight",
]
PROBE = [
    "attention_norm.weight",
    "+attention_norm.weight",
    "feed_forward.w1.weight",
    "feed_forward.w3.weight",
    "feed_forward.w2.weight",
    "ffn_norm.weight",
    "+ffn_norm.weight",
    "proj_out",
    "projection",
    "reverse",
    "short.interp",
    "long.interp",
    "exponent",
    "coefficients",
]


def operands(w):
    check(
        w.shape == (200704,)
        and w.dtype == torch.float32
        and torch.isfinite(w).all()
        and not w[199976:].view(torch.int32).any(),
        "flat weights",
    )
    p = {k: w[a:b] for k, (a, b) in spans().items()}
    out = {k: v for k, v in p.items() if "_memory." not in k}
    banks = ("short_memory.", "long_memory.")

    def pair(key):
        return torch.cat([p[b + key] for b in banks])

    for b in banks:
        out[b.split("_")[0] + ".interp"] = p[b + "value_interp"]
    out["proj_out"] = pair("proj_out.weight")
    out["exponent"] = pair("bandwidth_exponent").repeat_interleave(64)
    out["coefficients"] = torch.stack(
        [pair(k) for k in ("bandwidth_bias", "bandwidth_scale", "value_scale")], 1
    ).flatten()
    parts = [
        p[b + k].reshape(-1, 128)
        for b in banks
        for k in ("proj_kf.weight", "proj_v.weight")
    ]
    forward = torch.zeros(544, 128)
    forward[:512] = torch.cat([x[:128] for x in parts])
    forward[512:536] = torch.cat([x[128:] for x in parts])
    out["projection"] = forward.T.contiguous().flatten()
    reverse = torch.zeros(4, 136, 128)
    for i, j in enumerate((0, 2, 1, 3)):
        reverse[i, : len(parts[j])] = parts[j]
    out["reverse"] = reverse.flatten()
    check(
        len(out) == 12 and sum(x.numel() for x in out.values()) == 271136,
        "operand count",
    )
    return out


def markers(n, origin, w, order=LIVE, norm=None):
    out = operands(w)
    rows = [f"WEIGHTS START {n} {origin} {digest(w)}"]
    for k in order:
        if k.startswith("+"):
            rows.append(f"WEIGHTS REUSE {n} {k[1:]}")
            continue
        v = out.pop(k)
        rows.append(f"WEIGHTS USE {n} {k} {v.numel()} {digest(v)}")
        if k == "attention_norm.weight" and norm is not None:
            rows.extend(
                ["EXACT next_norm 8192 8192 -", f"NEXT NORM {n} {digest(norm)}"]
            )
    check(not out, "missing operand")
    return rows + [f"WEIGHTS DONE {n}"]


def live_events(n, origin, w):
    # Place the read checks before their consumers, and both norm reuses
    # after the corresponding backward branches have produced gradients.
    m = markers(n, origin, w)
    return [
        f"BEGIN LINKED {n}",
        *m[:3],
        f"POWER FORWARD {n}",
        m[3],
        "EXACT normalization 8192 8192 -",
        m[4],
        "DOT input.projection 32 128",
        m[5],
        "KEY short.packed 8192 8192 -",
        m[6],
        "KEY long.packed 8192 8192 -",
        m[7],
        "DOT memory_forward 32 128",
        *m[8:12],
        "DOT pair 32 128",
        "FF dw3 32768 32768 -",
        m[12],
        "FF bridge 16384 16384 -",
        "DOT memory_input 32 128",
        m[13],
        "DOT projection_weight 32 64",
        "DOT projection_input 128 136",
        m[14],
        f"DEVICE LOSS {n}",
        f"DONE LIVE UPDATE {n}",
        m[15],
        f"DONE LINKED {n}",
    ]


def verify_weights(rows, n, first, w):
    required = live_events(n, "seed" if n == first else "carry", w)
    anchors = set(required)
    check(
        [r for r in rows if r.lstrip().startswith("WEIGHTS") or r.strip() in anchors]
        == required,
        "weight sequence",
    )


def compare(raw, expected):
    rows = raw.read_text().splitlines()
    tags = (
        "TRANSITION",
        "FIXTURE",
        "EXACT",
        "ADAM",
        "GRAD",
        "DEVICE ROOT",
        "MATCH",
        "WEIGHTS",
        "NEXT",
        "REJECT",
        "CHECKED",
        "PASS TRANSITIONS",
        "EXIT",
    )
    check(
        rows
        and rows[-1] == "EXIT 0"
        and not any(
            any(s in r for s in ("Traceback (", "TT_FATAL", " ERROR:", "signal 15:"))
            for r in rows
        ),
        "exit",
    )
    actual = [r for r in rows if r.lstrip().startswith(tags)]
    check(len(actual) == len(expected) + 1, "event count")
    for a, b in zip(actual, expected + ["EXIT 0"], strict=True):
        check(a == b, f"event {a} expected {b}")


def audit(base, probe, handoff):
    torch.set_num_threads(1)
    src = base.parent / "references/stage0-cpu-v1/mosaic/inputs.safetensors"
    check(
        sha(src) == "6cf65c9a38da79f045ed5e7c993ca7dda3e80698a59c20988e5136e019ed6b87",
        "inputs",
    )
    x = load_file(src)["x"]
    seed = load_file(
        base / "series19/records/1/g319-effect1-130159/result.safetensors"
    )["initial"]
    check(digest(seed) == WEIGHTS, "seed")
    records = (HERE / "cpu22.log").read_text().splitlines()
    hashes = {
        int(r.split()[0]): r.split()[2]
        for r in (HERE.parent / "p150-distributed/cpu23.tsv").read_text().splitlines()
    }
    hashes[1] = "18fa9de33261db6f9ebada83d337895189593db68884ff2ebebd6f4e03d2896e"

    def fixture(i):
        job = "g328-grid-171647" if i == 1 else "g323-cpu-152810"
        path = base / job / f"step{i}/result.safetensors"
        check(sha(path) == hashes[i], "archive SHA")
        val = load_file(path)
        match, state = events(records, i)
        check(
            state_hash(val) == state
            and digest(val["loss"], val["g"], *(val[k] for k in FIELDS))
            == match.split()[-1],
            "record",
        )
        return val

    test = torch.arange(-100000, 100704, dtype=torch.float32)
    test[199976:] = 0
    test[[0, 199975]] = -0.0
    expected = []
    for i, w in enumerate((test, fixture(1)["w"]), 1):
        expected.extend(markers(i, "seed", w, PROBE))
        expected.append(f"CHECKED WEIGHTS {i} 12 271136")
    compare(probe, expected)
    print("PROBE CHECKED 2 12 271136")
    expected = []
    for i in (1, 53, 99):
        n = i + 1
        expected.append(f"TRANSITION {i} {n}")
        before, old = INITIAL, seed
        if i > 1:
            expected.append(f"FIXTURE {i - 1} {hashes[i - 1]}")
            prev = fixture(i - 1)
            before, old = state_hash(prev), prev["w"]
        saved = fixture(i)
        match, after = events(records, i)
        label = f"FIXTURE {i} {hashes[i]}"
        expected.extend(
            [
                label,
                *inputs(i, i, before),
                "EXACT packed.g 200704 200704 -",
                f"GRAD PACK {i} 13 21 199976 200704 {digest(saved['g'])}",
                "EXACT profile.sqrt 200704 200704 -",
                f"ADAM OUTPUT {i} {after}",
                f"DEVICE ROOT {i}",
                label,
                match,
                *(f"EXACT replay.{k} 200704 200704 -" for k in FIELDS),
            ]
        )
        current = operands(saved["w"])
        data = x.roll(i, 1)
        norm = (
            data
            * torch.rsqrt(data.square().mean(-1, keepdim=True) + 1e-5)
            * current["attention_norm.weight"]
        )
        check(norm.numel() == 8192 and torch.isfinite(norm).all(), "norm")
        expected.extend(markers(n, "carry", saved["w"], PROBE, norm))
        changed = sum(
            int((v.view(torch.int32) != current[k].view(torch.int32)).sum())
            for k, v in operands(old).items()
        )
        check(changed > 0, "negative control")
        expected.append(f"REJECT STALE {n} {changed}")
        print("RECONSTRUCTED", n, changed, digest(norm))
    compare(handoff, expected + ["PASS TRANSITIONS 3"])
    print("HANDOFF CHECKED 3 36 813408 24576")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "probe", "handoff"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.base, args.probe, args.handoff)
