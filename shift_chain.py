"""Start at a verified state, pass device-generated interpolation data to the VJP."""

import argparse
from pathlib import Path

from audit_live import sha
from device_profile import Root
from linked_step import open_device, run

# isort: split
from power_tt import Power

SIXTH = "c11f218a94a81ff047c7fa975a82c341c2bddd70fddafad81c201b924e3d739c"


TENTH = "68bc0068aa69e00e515bb969f244083ebdd3026bce7465fb6994c733faa148a1"


def train(previous, out, *, first=7):
    stop, expected = {7: (10, SIXTH), 11: (20, TENTH)}[first]
    if sha(previous) != expected:
        raise ValueError(f"invalid step {first - 1}")
    rt = open_device()
    try:
        root = Root(rt.device)
        power = Power(rt.device)
        for n in range(first, stop + 1):
            dst = out / f"step{n}"
            dst.mkdir()
            run(
                rt,
                n,
                previous,
                dst,
                device_root=root,
                device_power=power,
                device_shift=True,
            )
            previous = dst / "result.safetensors"
    finally:
        rt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--first", choices=(7, 11), type=int, default=7)
    args = p.parse_args()
    train(args.previous, args.out, first=args.first)
