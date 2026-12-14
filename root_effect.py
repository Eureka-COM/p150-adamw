"""Repeat the final TT stage, changing only sqrt in a separate CPU control."""

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.utils._python_dispatch import TorchDispatchMode

from step_from_tt import N, open_device, require, run, stack_study, words


class RoundedSqrt(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.sizes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.sqrt.default:
            (x,) = args
            if x.dtype != torch.float32 or x.device.type != "cpu":
                raise ValueError("unexpected root operand")
            self.sizes.append(x.numel())
            return x.double().sqrt().float()
        return func(*args, **(kwargs or {}))


def control(n, record):
    layer = stack_study.build(None)[0][0]
    params = list(layer.parameters())
    opt = torch.optim.AdamW(
        params,
        lr=5e-4,
        betas=(0.9, 0.99),
        eps=1e-6,
        weight_decay=0.01,
        foreach=False,
        fused=False,
    )
    offset = 0
    for p in params:
        end = offset + p.numel()
        p.grad = record["g"][offset:end].reshape_as(p).clone()
        offset = end
    if offset != N:
        raise ValueError("coverage")
    with RoundedSqrt() as mode:
        opt.step()
    if mode.sizes != [p.numel() for p in params]:
        raise ValueError(mode.sizes)
    print("INTERCEPT", n, len(mode.sizes), sum(mode.sizes))
    for key, field in (("m", "exp_avg"), ("v", "exp_avg_sq")):
        state = torch.cat([opt.state[p][field].flatten() for p in params])
        require("control." + key, state, record["cpu_" + key][:N])
    weight = torch.cat([p.detach().flatten() for p in params])
    require(
        "control.sqrt", record["tt_sqrt"][:N], record["v"][:N].double().sqrt().float()
    )
    require("control.w", record["tt_weight"][:N], weight)
    diff = ~words(weight, record["cpu_w"][:N])[0]
    print("EFFECT", n, int(diff.sum()), N)
    record["rounded_weight"] = weight


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("n", type=int, choices=(1, 2))
    cli.add_argument("front", type=Path)
    cli.add_argument("back", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    rt = open_device()
    try:
        for f in (args.front, args.back):
            print("SOURCE", f.name, hashlib.sha256(f.read_bytes()).hexdigest())
        record = run(rt, args.n, load_file(args.front), load_file(args.back))
        control(args.n, record)
        save_file({k: v.contiguous() for k, v in record.items()}, args.output)
        print("ARCHIVE", args.n, hashlib.sha256(args.output.read_bytes()).hexdigest())
    finally:
        rt.close()
