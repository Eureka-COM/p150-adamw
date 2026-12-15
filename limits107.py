"""Replay the previously unmeasured finite-difference overflow on both devices."""

import argparse
import struct
from pathlib import Path

from snapshot67 import require, sha

import boundary105 as driver
from readback107 import modules
from regression105 import CANDIDATE

KEYS = ("zero", "quarter", "half", "default", "undefined")


def vector(_seed, k, n):
    if k == "undefined":
        return (
            (bytes(4096), struct.pack("<I", 0x7FC01234) * 1024, bytes(4096))
            if not n
            else bytes(4096)
        )

    def bits(tag):
        vals = []
        for i in range(1024):
            sign = (i % 2) << 31
            if tag == "w":
                v = 0x3F800000 | sign
            elif tag == "m":
                v = (0x7F7FFFFF if i % 8 < 4 else 0x7EFFFFFF) | (sign ^ 0x80000000)
            elif tag == "v":
                v = 0x3F800000
            elif n == 1:
                v = (0x7F7FFFFF if i % 4 < 2 else 0x7EFFFFFF) | sign
            else:
                v = 0x3E000000 | sign
            vals.append(v)
        return struct.pack("<1024I", *vals)

    return tuple(bits(f) for f in "wmv") if not n else bits("g")


def config(k):
    beta = {"zero": 0.0, "quarter": 0.25, "half": 0.5, "default": 0.9, "undefined": 0.9}
    return 5e-4, beta[k], 0.99, 0.0 if k == "undefined" else 1e-6, 0.01


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("cuda", "sim"))
    mode = p.parse_args().mode
    require(sha(driver.writer_source().encode()) == CANDIDATE, "writer")
    driver.LABELS = KEYS
    driver.vector = vector
    driver.batch.ALT.update({k: config(k) for k in KEYS})
    folder = Path(mode)
    folder.mkdir()
    (driver.gpu if mode == "cuda" else driver.simulate)(folder, 0)
    modules()
    print("FINISHED", mode)
