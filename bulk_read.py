"""Four independent batches per dispatch group, fixed CPU-generated inputs only."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from g3_two_cpu import cases
from live_batch import capture, digest, factory_for, open_device
from live_update import match
from step_from_tt import require

# isort: split
from ffn_cases import capture as ffn
from read_softmax import softmax
from sleef_silu import activation, validate


def group(rt, index, rows):
    scores, mask, p, a = (
        torch.cat(xs, 1).contiguous() for xs in zip(*rows, strict=True)
    )
    print("BATCH", index - 3, index, digest(scores, mask, a), flush=True)
    prob = rt.chips(softmax(rt, rt.rep(scores), mask))
    require(f"group.{index}.prob", prob, p)
    y, z = activation(rt, rt.rep(a), wide=True)
    require(f"group.{index}.silu", rt.chips(y), F.silu(a))
    require(f"group.{index}.sigmoid", rt.chips(z), a.sigmoid())


def run(rt):
    rows = []
    for i, w, _, _, g, _, after, loss in cases(100, with_loss=True):
        match(i, loss, g, after)
        make = factory_for(w)
        a = ffn(i, factory=make)["gate"].unsqueeze(1)
        validate(a, wide=True)
        t = capture(i, factory=make)
        rows.append((t["s"], t["mask"], t["p"], a))
        if len(rows) == 4:
            group(rt, i, rows)
            rows.clear()
    print("DONE GROUPS", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    ap.parse_args()
    rt = open_device()
    try:
        run(rt)
    finally:
        rt.close()
