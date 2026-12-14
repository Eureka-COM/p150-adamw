"""Test exp on the leaky-key path separately from sigmoid on the read path."""

import argparse
from pathlib import Path

import torch

from g3_two_cpu import cases
from live_batch import capture, factory_for, open_device, save
from live_update import match

# isort: split
from arm_gate import exp32
from projection_bits import refined_mac
from read_gate import precise_exp
from sleef_silu import bounded_exp

from step_from_tt import words


def key_samples():
    args, targets = [], []
    for n, w, _, _, g, _, after, loss in cases(100, with_loss=True):
        match(n, loss, g, after)
        t = capture(n, factory=factory_for(w))
        for part in t["kf"].unbind(1):
            gate = part[..., 132:].clamp_max(15.0)
            args.append(gate)
            targets.append(gate.exp())
    return tuple(torch.stack(xs).reshape(1, 1, 800, 64) for xs in (args, targets))


def run(rt, folder):
    x, y = key_samples()
    print("RANGE", float(x.min()), float(x.max()), flush=True)
    if not torch.isfinite(x).all() or x.abs().max() > 4.5:
        raise ValueError("outside probe range")
    tt = rt.ttnn.tt
    z = rt.rep(x)
    result = {"input": x, "target": y}

    def constant(v):
        return rt.rep(torch.full_like(x, v))

    for key, op in (
        ("native", lambda: tt.exp(z)),
        (
            "sleef",
            lambda: bounded_exp(
                tt, z, constant, lambda a, b, c: refined_mac(tt, a, b, c)
            ),
        ),
        ("precise", lambda: precise_exp(rt, z)),
        ("arm", lambda: exp32(rt, z)),
    ):
        value = rt.chips(op()).contiguous().clone()
        eq, first = words(value, y)
        result[key] = value
        print(
            "EXP",
            key,
            int(eq.sum()),
            eq.numel(),
            int(eq.reshape(100, 512).all(1).sum()),
            first,
            flush=True,
        )
    save(folder / "keys.safetensors", result)
    print("DONE EXP PROBE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    rt = open_device()
    try:
        run(rt, args.folder)
    finally:
        rt.close()
