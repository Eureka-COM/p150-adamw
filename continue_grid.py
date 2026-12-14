"""Continue the verified grid run with TT roots. Refuse a changed predecessor."""

import argparse
from pathlib import Path

from audit_live import sha
from device_profile import Root
from linked_step import open_device, run

THIRD = "1d99f505e23ec26a43220fd0b970a7ccff3f691b291cd17eb1488e36ca2d26ac"


def continue_run(previous, out):
    if sha(previous) != THIRD:
        raise ValueError("unexpected third result")
    rt = open_device()
    try:
        root = Root(rt.device)
        for n in range(4, 7):
            folder = out / f"step{n}"
            folder.mkdir()
            run(rt, n, previous, folder, device_root=root)
            previous = folder / "result.safetensors"
    finally:
        rt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    continue_run(args.previous, args.out)
