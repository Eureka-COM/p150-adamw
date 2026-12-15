"""Reproduce the branch falsification using only the immediately prior CUDA state."""

import struct
import sys
from pathlib import Path

from snapshot67 import require, sha

import challenge106 as c
import integer106 as f
from exact106 import SEED


def words(data):
    return struct.unpack("<1024I", data)


def check(root):
    raw = (root / "gpu/states.bin").read_bytes()
    require(
        sha(raw) == "ac1a1249ffa96fafcb931a947ea29fbccbd6372c00c5c72c598f48467bfc42b3",
        "raw",
    )
    totals = {}
    for index in (4, 5, 6, 7):
        mix = struct.unpack("<I", struct.pack("<f", 1 - c.BETAS[index]))[0]
        comp = f.fma(mix ^ f.SIGN, f.ONE, f.ONE)
        count = 0
        for j, key in enumerate(c.LABELS):
            if not key.endswith(f"_{index}"):
                continue
            prior = words(c.vector(SEED, key, 0)[1])
            for n in range(1, 5):
                pos = 12288 * ((n - 1) * 44 + j) + 4096
                ref = words(raw[pos : pos + 4096])
                g = words(c.vector(SEED, key, n))
                for prev, grad, current in zip(prior, g, ref, strict=True):
                    delta = f.fma(grad, f.ONE, prev ^ f.SIGN)
                    start = f.fma(delta, mix, prev)
                    end = f.fma(delta ^ f.SIGN, comp, grad)
                    expected, wrong = (
                        (end, start) if mix >= 0x3F000000 else (start, end)
                    )
                    require(expected == current, "correct branch")
                    count += wrong != current
                prior = ref
        print("OPPOSITE", index, f"{mix:08x}", count, "of", 16384)
        totals[index] = count
    require(totals == {4: 3196, 5: 3128, 6: 3140, 7: 8174}, "sensitivity")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
