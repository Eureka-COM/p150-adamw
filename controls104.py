"""Independent counterfactuals. Only compare against sealed GPU output offline."""

import struct
import sys
from pathlib import Path

from snapshot67 import require, sha

from batch103 import words
from holdout104 import sample, weights
from independent104 import coefficients, update

ORDER = (
    ["negzero", "none", "tiny", "large", "overflow", "nan", "infinity", "cancel", "sparse", "lr", "beta", "eps", "wd"]
)
SEED = 268009059154678679879100559448288005411
PIN = "41e62c78b715445aa71c2bec80396885065f3d46127c8bd531fc051c7fd1d1d2"
DIFF = {
    "none": 8913,
    "negzero": 0,
    "tiny": 2467,
    "lr": 4096,
    "beta": 11277,
    "eps": 2997,
    "wd": 4096,
}


def changed(a, b):
    return sum(
        x != y
        for x, y in zip(
            struct.iter_unpack("<I", a), struct.iter_unpack("<I", b), strict=True
        )
    )


def perturb(key, g):
    if key == "none" and g is None:
        return bytes(words(key) * 4)
    if key not in ("negzero", "tiny"):
        return g
    altered = bytearray(g)
    for i, (u,) in enumerate(struct.iter_unpack("<I", g)):
        if key == "negzero" and u == 0x80000000:
            struct.pack_into("<I", altered, i * 4, 0)
        if key == "tiny" and 0 < (u & 0x7FFFFFFF) < 0x800000:
            struct.pack_into("<I", altered, i * 4, u & 0x80000000)
    return bytes(altered)


def run(path):
    blob = path.read_bytes()
    require(sha(blob) == PIN, "standard")
    stride = len(blob) // 4
    pos = 0
    for key in ORDER:
        width = words(key) * 12
        if key in DIFF:
            total = inputs = 0
            state = weights(SEED, key) + bytes(2 * width // 3)
            for n in range(1, 5):
                expected = blob[pos + stride * (n - 1) : pos + stride * (n - 1) + width]
                g = sample(SEED, key, n)
                mod = perturb(key, g)
                if g is not None:
                    inputs += changed(g, mod)
                else:
                    inputs += 1
                settings = "base" if key in ("lr", "beta", "eps", "wd") else key
                state = update(state, mod, coefficients(settings, n))
                total += changed(state, expected)
            require(total == DIFF[key], key)
            print(key, "changed inputs", inputs, "changed state words", total)
        pos += width
    require(pos == stride, "coverage")
    print("PASS", len(DIFF))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
