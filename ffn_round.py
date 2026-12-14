"""Separate exp, denominator rounding and division on the failing block, then retest all."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from g3_two_cpu import cases
from live_batch import digest, factory_for, open_device, save
from live_update import match
from read_order import fused
from step_from_tt import require, words

# isort: split
from ffn_cases import capture
from norm_bits import quotient
from projection_bits import compensated_mac, refined_mac
from sleef_silu import activation, bounded_exp, validate


def probe(rt, a, folder):
    tt = rt.ttnn.tt
    x = rt.rep(a)

    def c(v):
        return rt.rep(torch.full_like(a, v))

    ref = bounded_exp(
        torch, -a, lambda v: torch.full_like(a, v), fused, min_k=-7, max_k=7
    )
    values = {"x": a, "exp": ref, "target": a.sigmoid()}
    for name, op in (
        ("old", compensated_mac),
        ("new", lambda u, v, w: refined_mac(tt, u, v, w)),
    ):
        e = bounded_exp(tt, tt.neg(x), c, op, min_k=-7, max_k=7)
        for key, y, gold in (
            ("exp", e, ref),
            ("den", e + 1.0, ref + 1.0),
            ("sigmoid", quotient(tt, c(1.0), e + 1.0), a.sigmoid()),
        ):
            actual = rt.chips(y).contiguous().clone()
            values[name + key] = actual
            eq, first = words(actual, gold)
            print("ROUND", name, key, int(eq.sum()), eq.numel(), first, flush=True)
    save(folder / "round.safetensors", values)


def run(rt, folder, full):
    rows = []
    for n, w, _, _, g, _, after, loss in cases(100, with_loss=True):
        match(n, loss, g, after)
        if not full and n <= 96:
            continue
        a = capture(n, factory=factory_for(w))["gate"].unsqueeze(1)
        validate(a, wide=True)
        rows.append(a)
        if n % 4:
            continue
        a = torch.cat(rows, 1).contiguous()
        rows.clear()
        if not full:
            probe(rt, a, folder)
            return
        print("FFN GROUP", n, digest(a), flush=True)
        u, v = activation(rt, rt.rep(a), wide=True, refine=True)
        require(f"new.{n}.silu", rt.chips(u), F.silu(a))
        require(f"new.{n}.sigmoid", rt.chips(v), a.sigmoid())
    print("DONE FFN GROUPS", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("previous", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    rt = open_device()
    try:
        run(rt, args.folder, args.full)
    finally:
        rt.close()
