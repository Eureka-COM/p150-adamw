"""Verify the weight handoff and archived AdamW replay as a single ordered trace."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_constants import marker
from audit_live import check, digest, sha, spans
from audit_packed import WEIGHTS, trace
from audit_weights import PROBE, markers


def expected(base, count):
    inputs = base.parent / "references/stage0-cpu-v1/mosaic/inputs.safetensors"
    check(
        sha(inputs)
        == "6cf65c9a38da79f045ed5e7c993ca7dda3e80698a59c20988e5136e019ed6b87",
        "input file",
    )
    x = load_file(inputs)["x"]
    w = load_file(base / "series19/records/1/g319-effect1-130159/result.safetensors")[
        "initial"
    ]
    check(digest(w) == WEIGHTS, "seed")
    a, b = spans()["attention_norm.weight"]
    seq = ["TARGET 1chip [0]", "INITIAL " + WEIGHTS]
    for n, step in enumerate(trace(base, count), 1):
        data = x.roll(n - 1, 1)
        norm = data * torch.rsqrt(data.square().mean(-1, keepdim=True) + 1e-5) * w[a:b]
        check(norm.numel() == 8192 and torch.isfinite(norm).all(), "normalization")
        seq.extend(markers(n, "seed" if n == 1 else "carry", w, PROBE, norm))
        seq.extend(step)
        job = "g328-grid-171647" if n < 3 else "g323-cpu-152810"
        src = base / job / f"step{n}/result.safetensors"
        check(sha(src) == step[0].split()[-1], "weight file")
        w = load_file(src)["w"]
    return seq


ENVIRONMENT = "PASS environment 1chip {'torch': '2.11.0+cpu', 'safetensors': '0.8.0'}"


def combined_sequence(control, count):
    seq = []
    n = 0
    for row in control:
        if row.startswith("WEIGHTS START "):
            n += 1
        if row == "EXACT next_norm 8192 8192 -":
            seq.append(f"FILL {n} 1 norm_default 1 1 64 1 3f800000 0")
        if row.startswith(f"FIXTURE {n} "):
            seq.append(f"FILLED {n} device 1 64")
        if row == "EXACT profile.sqrt 200704 200704 -":
            seq.append(marker(n))
        seq.append(row)
    check(n == count and len(seq) == len(control) + 3 * count, "combined inventory")
    return seq


def audit(base, raw, snapshot=None, *, combined=False):
    buf = raw.read_bytes()
    if snapshot is not None:
        data = snapshot.read_bytes()
        check(data.endswith(b"\n") and buf.startswith(data), "snapshot")
        buf = data
    rows = buf.decode().splitlines()
    count = sum(r.startswith("REPLAY STATE ") for r in rows)
    check(1 <= count <= 100, "length")
    check(
        not any(
            t in r
            for r in rows
            for t in ("TT_FATAL", " ERROR:", "Traceback (", "signal 15:")
        ),
        "failure",
    )
    start = rows.index("TARGET 1chip [0]")
    seq = list(expected(base, count))
    if combined:
        seq = combined_sequence(seq, count)
    if snapshot is None:
        check(count == 100 and rows[-1] == "EXIT 0", "final")
        seq.append("PASS VIEW REPLAY 100")
    else:
        check(count < 100 and len(rows) == start + len(seq), "prefix")
    tags = tuple(
        {r.split()[0] + " " for r in seq} | {"EXIT ", "PASS ", "FILL", "SCALARS"}
    )
    before = rows[:start]
    check(before.count(ENVIRONMENT) <= 1, "duplicate environment")
    outside = [row for row in before if row != ENVIRONMENT] + rows[start + len(seq) :]
    check(
        [r for r in outside if r.lstrip().startswith(tags)]
        == ([] if snapshot else ["EXIT 0"]),
        "extra marker",
    )
    check(rows[start : start + len(seq)] == seq, "weight transcript")
    if combined:
        print("COMBINED", count, "norm ones", count * 64, "AdamW", count * 401408)
    print(
        "WEIGHT REPLAY",
        "PREFIX" if snapshot else "FINAL",
        count,
        "carry",
        count - 1,
        "operands",
        count * 271136,
        "norm",
        count * 8192,
        "state",
        count * 599928,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--combined", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    audit(args.base, args.raw, args.snapshot, combined=args.combined)
