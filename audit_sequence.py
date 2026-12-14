"""Check the unabridged order and completeness of simulator comparisons."""

import argparse
from pathlib import Path


def expected():
    for t in range(1, 101):
        for key in ("m", "v", "sqrt", "scaled", "denom", "q", "w", "zero_w"):
            yield f"CELL {t} sequence {key} 1024 1024 -"


def audit(lines):
    actual = [s for s in lines if s.startswith(("CELL ", "SAVE ", "RESTORE ", "DONE "))]
    full = list(expected())
    digest = "0952f4c43ee1abbf4aa2a3a385fb6f81283ba43c573122bb3416127a80284e48"
    target = (
        full
        + ["DONE sequence 100"]
        + full[:400]
        + ["SAVE " + digest, "RESTORE " + digest]
    )
    target.extend(s.replace(" sequence ", " resume ") for s in full[400:])
    target.append("DONE resume 100")
    if len(actual) != len(target):
        raise ValueError(f"record count {len(actual)} vs {len(target)}")
    for i, (left, right) in enumerate(zip(actual, target, strict=True)):
        if left != right:
            raise ValueError(f"record {i}: {left!r} vs {right!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    audit(line for p in args.logs for line in p.read_text().splitlines())
    print(
        "PASS 100 continuous and 50+50 restarted steps, 8 comparisons each, 1024 FP32 values per comparison"
    )
