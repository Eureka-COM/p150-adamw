"""Train from the fixture, using only the immediately preceding state to resume."""

import argparse
from pathlib import Path

from linked_step import open_device, run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, choices=range(1, 101), default=3)
    args = p.parse_args()
    rt = open_device()
    try:
        previous = None
        for n in range(1, args.steps + 1):
            folder = args.out / f"step{n}"
            folder.mkdir()
            run(rt, n, previous, folder)
            previous = folder / "result.safetensors"
    finally:
        rt.close()
