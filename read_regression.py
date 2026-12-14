"""Replay selected CPU operands on TT, separating the 100 host checks from device samples."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from g3_two_cpu import cases
from live_batch import capture, factory_for, open_device
from live_update import match
from read_order import fused
from step_from_tt import require

# isort: split
from arm_gate import sigmoid
from ffn_cases import capture as ffn
from read_softmax import softmax
from sleef_silu import activation, bounded_exp, validate


def run(rt):
    for i, w, _, _, g, _, after, loss in cases(100, with_loss=True):
        match(i, loss, g, after)
        make = factory_for(w)
        a = ffn(i, factory=make)["gate"]
        validate(a, wide=True)
        den = 1 + bounded_exp(
            torch, -a, lambda v, a=a: torch.full_like(a, v), fused, min_k=-7, max_k=7
        )
        require(f"cpu.{i}.silu", a / den, F.silu(a))
        require(f"cpu.{i}.sigmoid", 1 / den, a.sigmoid())
        if i not in (1, 2, 3, 5, 63, 65, 96, 99, 100):
            continue
        print("DEVICE SAMPLE", i, flush=True)
        t = capture(i, factory=make)
        gl = t["vg"][..., 128:].transpose(2, 3).reshape(1, 8, 64, 1)
        s = softmax(rt, rt.rep(t["s"]), t["mask"])
        require(f"tt.{i}.prob", rt.chips(s), t["p"])
        p = sigmoid(rt, rt.rep(gl.contiguous()))
        require(f"tt.{i}.gate", rt.chips(p), t["rg"])
        y, z = activation(rt, rt.rep(a.unsqueeze(1)), wide=True, refine=True)
        require(f"tt.{i}.silu", rt.chips(y).squeeze(1), F.silu(a))
        require(f"tt.{i}.sigmoid", rt.chips(z).squeeze(1), a.sigmoid())
    print("DONE REGRESSION", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    rt = open_device()
    try:
        run(rt)
    finally:
        rt.close()
