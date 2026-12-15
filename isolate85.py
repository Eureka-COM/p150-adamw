"""Extract just the signed FP32 gradient for the first-update control."""

import sys
from pathlib import Path

from audit_norm50 import read, tensors
from snapshot67 import require, sha

from pages85 import GRAD, SIZE, TT


def isolate(path):
    shape, data = tensors(read(path, TT))["g"]
    require(
        shape == [200704] and not any(data[SIZE:]) and sha(data[:SIZE]) == GRAD,
        "gradient",
    )
    return data[:SIZE]


if __name__ == "__main__":
    with Path("isolated85.bin").open("xb") as f:
        f.write(isolate(Path(sys.argv[1])))
    print("GRADIENT", GRAD)
