"""Isolate the G3 gate at the initial and updated weights."""

import argparse
from pathlib import Path

from live_batch import FIRST, capture, factory_for, open_device, read_state, stack_study

# isort: split
from read_gate import gate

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
            gl = t["vg"][..., 128:].transpose(2, 3).reshape(1, 8, 64, 1)
            p = gate(rt, rt.rep(gl.contiguous()))
            require("read_gate." + str(n), rt.chips(p), t["rg"])
    finally:
        rt.close()
