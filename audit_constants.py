"""Reconstruct coefficient bits without torch, the G3 model or the simulator."""

import hashlib
import math
import struct
from pathlib import Path


def bits(n):
    if not 1 <= n <= 100:
        raise ValueError("step")
    return struct.pack(">ff", 0.1, math.sqrt(1 - (99 / 100) ** n))


def marker(n):
    return f"SCALARS {n} {bits(n).hex()}"


def audit(path, *, legacy=False):
    rows = path.read_text().splitlines()
    if (
        not rows
        or rows[-1] != "EXIT 0"
        or any(
            t in row
            for row in rows
            for t in ("Traceback (", "TT_FATAL", " ERROR:", "signal 15:")
        )
    ):
        raise ValueError("termination")
    expected = ["TARGET 1chip [0]"]
    for n in range(1, 101):
        if not legacy:
            expected.append(marker(n))
        b = bits(n)
        h = hashlib.sha256()
        for word in (b[:4], b[4:]):
            h.update(word[::-1] * 200704)
        expected.append(f"CONSTANTS {n} 401408 {h.hexdigest()}")
    expected += ["PASS CONSTANTS 100", "EXIT 0"]
    if [
        r
        for r in rows
        if r.lstrip().startswith(
            ("TARGET", "SCALARS", "CONSTANTS", "PASS CONSTANTS", "EXIT")
        )
    ] != expected:
        raise ValueError("constant sequence")
    print("VERIFIED CONSTANTS", 100, 40140800, "baseline" if legacy else "device")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    audit(args.file, legacy=args.legacy)
