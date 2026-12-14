"""Compare both gate algorithms on 100 saved CPU batches, on a single TT chip."""

import argparse
from pathlib import Path

from live_batch import open_device, save
from live_reverse import source

# isort: split
from arm_gate import sigmoid

from step_from_tt import require, words

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("gates", type=Path)
    args = ap.parse_args()
    data = source(args.gates)
    rt = open_device()
    try:
        eq, _ = words(data["observed"], data["target"])
        print("OLD", int(eq.sum()), eq.numel(), flush=True)
        out = rt.chips(sigmoid(rt, rt.rep(data["input"])))
        save(args.folder / "arm.safetensors", {"gate": out.contiguous()})
        require("arm.gate", out, data["target"])
    finally:
        rt.close()
