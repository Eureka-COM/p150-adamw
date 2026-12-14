"""Test softmax in isolation. No CPU probability is a device operand."""

import argparse
from pathlib import Path

from live_batch import FIRST, capture, factory_for, open_device, read_state, stack_study

# isort: split
from read_softmax import softmax

from step_from_tt import require

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    w, _, _ = read_state(args.previous, FIRST)
    rt = open_device()
    try:
        for n, make in ((1, stack_study.build), (2, factory_for(w))):
            t = capture(n, factory=make)
            p = softmax(rt, rt.rep(t["s"]), t["mask"])
            require("softmax." + str(n), rt.chips(p), t["p"])
    finally:
        rt.close()
