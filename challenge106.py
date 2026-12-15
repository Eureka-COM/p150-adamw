"""Unseen, seeded AdamW test vectors for the frozen 105 writers."""

import argparse
import hashlib
import struct
from pathlib import Path

from snapshot67 import require, sha

import boundary105 as driver
from regression105 import CANDIDATE

BETAS = (
    0.0,
    2**-26,
    0.125,
    0.35,
    0.5 - 2**-25,
    0.5,
    0.5 + 2**-26,
    0.5 + 2**-25,
    0.65,
    0.9,
    1 - 2**-20,
)
FAMILIES = ("dense", "small", "zero", "special")
LABELS = tuple(f"{kind}_{i}" for kind in FAMILIES for i in range(len(BETAS)))
SIGN = 1 << 31


def settings(key):
    kind, i = key.split("_")
    return 0.0005, BETAS[int(i)], (0.999 if kind == "small" else 0.99), 1e-6, 0.01


def vector(seed, key, n):
    kind, _ = key.split("_")
    code = hashlib.shake_256(f"106:{seed}:{key}:{n}".encode()).digest(12288)
    rows = []
    for i, (a, b, c) in enumerate(struct.iter_unpack("<3I", code)):

        def finite(u, lo, span):
            return (u & 0x807FFFFF) | ((lo + ((u >> 23) % span)) << 23)

        if n == 0:
            if kind == "zero":
                w, m, v = ((i & 1) * SIGN, ((i >> 1) & 1) * SIGN, 0)
            elif kind == "small":
                w, m, v = finite(a, 114, 12), 0, 0
            else:
                w, m, v = (
                    finite(a, 115, 14),
                    finite(b, 90, 39),
                    finite(c, 77, 45) & 0x7FFFFFFF,
                )
            rows.append((w, m, v))
            continue
        if kind == "dense":
            g = finite(a, (110, 45, 115, 60)[n - 1], 25)
        elif kind == "small":
            # Tiny nonzero increments near the lower limit of the second moment.
            g = (a & SIGN) | (
                (a & 0x7FFFFF) if i % 2 else (finite(b, 52, 24) & 0x7FFFFFFF)
            )
        elif kind == "zero":
            g = ((i >> (n + 1)) & 1) * SIGN
        elif n == 2 and i % 4 != 0:
            g = (a & SIGN) | [0, 0x7F800001 | (a & 0x3FFFFF), 0x7F800000, 0x7F7FFFFF][
                i % 4
            ]
        else:
            g = finite(a, 109, 20)
        rows.append(g)
    if n == 0:
        return tuple(struct.pack("<1024I", *v) for v in zip(*rows, strict=True))
    return struct.pack("<1024I", *rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("gpu", "simulate"))
    mode = p.parse_args().mode
    seed = int(Path("seed").read_text())
    require(
        0 <= seed < 2**128 and sha(driver.writer_source().encode()) == CANDIDATE,
        "freeze",
    )
    driver.batch.ALT.update({k: settings(k) for k in LABELS})
    driver.LABELS = LABELS
    driver.vector = vector
    folder = Path(mode)
    folder.mkdir()
    (driver.gpu if mode == "gpu" else driver.simulate)(folder, seed)
    print("DONE", mode)
