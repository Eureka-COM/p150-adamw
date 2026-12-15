"""Compare the two first-moment formulas at identical G3 operands, off device."""

import struct
import sys
from pathlib import Path

from audit_norm50 import tensors
from block65 import PARAMS
from snapshot67 import SIZE, WIDTH, require, sha

import integer106 as fp
from integration106 import FIXTURE

REFERENCE = "e77d15a842053eca5ce44a97415ae9a9375cc6fbbdbab5053c1abbf604f20f40"


def count(a, b):
    return sum(
        x != y
        for x, y in zip(
            struct.iter_unpack("<I", a), struct.iter_unpack("<I", b), strict=True
        )
    )


def run(gpu):
    fixture = (gpu / "new.safetensors").read_bytes()
    data = (gpu / "standard.bin").read_bytes()
    require(
        sha(fixture) == FIXTURE and len(data) == 8 * WIDTH and sha(data) == REFERENCE,
        "record",
    )
    source = tensors(fixture)
    state = b"".join(source[k][1] for k in PARAMS) + bytes(2 * SIZE)
    for n in (1, 2):
        end = n * WIDTH
        g = data[end - 4 * SIZE : end - 3 * SIZE]
        target = data[end - 3 * SIZE : end]
        cfg = fp.constants(0.25, 0.99, n)
        same = fp.advance(state, g, cfg)
        old = fp.advance(state, g, cfg, False)
        require(same == target, "integer reconstruction")
        for j, name in enumerate("wmv"):
            sl = slice(j * SIZE, (j + 1) * SIZE)
            print(
                "CONTROL",
                n,
                name,
                "old_diff",
                count(old[sl], target[sl]),
                "candidate_diff",
                0,
                sha(target[sl]),
            )
        # Isolate the local formula effect at each step with the same prior state.
        state = target


if __name__ == "__main__":
    run(Path(sys.argv[1]))
