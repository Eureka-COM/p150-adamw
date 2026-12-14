"""CPU analysis over 100 updates followed by one isolated TT gate replay."""

import argparse
import ctypes
from pathlib import Path

import torch
from torch.nn import functional as F

from g3_two_cpu import cases
from live_batch import capture, factory_for
from live_update import match
from read_order import sleef, total

# isort: split
from ffn_cases import capture as ffn
from stack_bitwise import words

expf = ctypes.CDLL("libm.so.6").expf
expf.argtypes = [ctypes.c_float]
expf.restype = ctypes.c_float


def probe(i, make):
    t = capture(i, factory=make)
    gl = t["vg"][..., 128:].transpose(2, 3).reshape(1, 8, 64, 1)
    s = t["s"]
    valid = t["mask"]
    z = torch.where(valid, s - s.amax(-1, keepdim=True), 0.0)
    e = torch.where(valid | ~valid.any(-1, keepdim=True), sleef(z), 0.0)
    prob = e * (1 / total(e, 16))
    gate = 1 / (1 + (-gl.double()).exp().float())
    libm = 1 / (
        1 + torch.tensor([expf(-float(v)) for v in gl.flatten()]).reshape_as(gl)
    )
    a = ffn(i, factory=make)["gate"]
    den = 1 + sleef(-a)
    print(
        "RANGES",
        i,
        gl.abs().max().item(),
        z.min().item(),
        a.abs().max().item(),
        flush=True,
    )
    for key, x, ref in (
        ("libm", libm, t["rg"]),
        ("prob", prob, t["p"]),
        ("gate", gate, t["rg"]),
        ("silu", a / den, F.silu(a)),
        ("sigmoid", 1 / den, a.sigmoid()),
    ):
        eq, first = words(x, ref)
        print("PROBE", i, key, int((~eq).sum()), eq.numel(), first, flush=True)

    return gl, t["rg"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    gates = []
    for i, w, m, v, g, spans, after, loss in cases(100, with_loss=True):
        match(i, loss, g, after)
        gates.append(probe(i, factory_for(w)))
    print("DONE CPU SWEEP", flush=True)
    from read_gate import gate as device_gate

    from live_batch import open_device, save

    x, y = [torch.cat(seq).reshape(1, 1, 800, 64) for seq in zip(*gates, strict=True)]
    rt = open_device()
    try:
        actual = rt.chips(device_gate(rt, rt.rep(x)))
        eq, first = words(actual, y)
        print("DEVICE GATES", int(eq.sum()), eq.numel(), first)
        for i, row in enumerate(eq.reshape(100, 512), 1):
            if not row.all():
                print("GATE DIFF", i, int((~row).sum()), flush=True)
        save(
            args.folder / "gates.safetensors",
            {"input": x, "target": y, "observed": actual.contiguous()},
        )
    finally:
        rt.close()
