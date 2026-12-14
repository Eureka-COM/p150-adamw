"""Repeat an archived final stage with the scalar MSE calculated on TT."""

import argparse
from pathlib import Path

from connected_step import FIRST, SECOND
from live_batch import open_device, read_state
from live_reverse import source
from live_update import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("n", type=int, choices=(2, 3))
    ap.add_argument("front", type=Path)
    ap.add_argument("back", type=Path)
    args = ap.parse_args()
    state = read_state(args.previous, FIRST if args.n == 2 else SECOND)
    rt = open_device()
    try:
        run(
            rt,
            args.n,
            state,
            source(args.front),
            source(args.back),
            args.folder,
            device_loss=True,
        )
    finally:
        rt.close()
