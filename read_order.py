"""Isolate the operation order on the host. Diagnostic, independent of device checks."""

import argparse
from pathlib import Path

import torch

from live_batch import FIRST, capture, factory_for, read_state, stack_study

# isort: split
from ffn_cases import compare
from sleef_silu import bounded_exp


def fused(x, y, z):
    return (x.double() * y.double() + z.double()).float()


def sleef(x):
    return bounded_exp(torch, x, lambda v: torch.full_like(x, v), fused, min_k=-64)


def total(x, lanes):
    x = sum(x.split(lanes, -1))
    while lanes > 1:
        lanes //= 2
        left, right = x.split(lanes, -1)
        x = left + right
    return x


def probe(n, make):
    t = capture(n, factory=make)
    print("DIAGNOSTIC", n)
    gl = t["vg"][..., 128:].transpose(2, 3).reshape(1, 8, 64, 1)
    for name, exp in (
        ("sleef", sleef),
        ("double", lambda x: x.double().exp().float()),
        ("float", torch.exp),
    ):
        compare(name + ".gate", 1 / (1 + exp(-gl)), t["rg"])
    s = t["s"]
    valid = t["mask"]
    reduced = s - s.amax(-1, keepdim=True)
    z = torch.where(valid, reduced, 0.0)
    print("RANGE", z.min().item(), z.max().item())
    for name, exp in (
        ("sleef", sleef),
        ("double", lambda x: x.double().exp().float()),
        ("float", torch.exp),
    ):
        e = torch.where(valid | ~valid.any(-1, keepdim=True), exp(z), 0.0)
        for width in (8, 16):
            p = e * (1 / total(e, width))
            compare(name + f".p{width}", p, t["p"])
    for mem in t["kf"].unbind(1):
        _, d, g = mem.split((128, 4, 4), -1)
        logs = (-d.abs()).reshape(1, 2, 32, 4).permute(0, 1, 3, 2).cumsum(-1)
        mat = (logs.unsqueeze(-1) - logs.unsqueeze(-2)).clamp_max(0)
        for key, x in (("key", g), ("carry", logs[:, 1]), ("matrix", mat)):
            compare("double." + key, x.double().exp().float(), x.exp())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    w, _, _ = read_state(args.previous, FIRST)
    probe(1, stack_study.build)
    probe(2, factory_for(w))
