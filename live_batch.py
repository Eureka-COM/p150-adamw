"""Rebuild G3 forward operands from the preceding TT update, never from CPU targets."""

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from step_from_tt import PADDED, N, open_device, stack_study

# isort: split
from joined_backward import run as joined
from memory_tape import capture
from stack_bitwise import words

FIRST = "274c81e7335ac3b0d6db011c32642f8e126ca92b285c3d3d5320141f4853ef38"


def digest(*values):
    h = hashlib.sha256()
    for v in values:
        h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def layout(layer):
    names = []
    i = 0
    for key, p in layer.named_parameters():
        names.append((key, i, i + p.numel()))
        i += p.numel()
    if len(names) != 21 or i != N:
        raise ValueError("layout")
    return names


def factory_for(w):
    if (
        w.dtype != torch.float32
        or w.shape != (PADDED,)
        or not torch.isfinite(w).all()
        or w[N:].view(torch.int32).any()
    ):
        raise ValueError("state")

    def factory(rt):
        net, ctx, x = stack_study.build(rt)
        layer = net[0]
        params = dict(layer.named_parameters())
        with torch.no_grad():
            for name, start, end in layout(layer):
                params[name].copy_(w[start:end].view_as(params[name]))
        return net, ctx, x

    return factory


def read_state(path, expected):
    state = load_file(path)
    seq = [state[k] for k in ("w", "m", "v")]
    for v in seq:
        if (
            v.shape != (PADDED,)
            or v.dtype != torch.float32
            or not torch.isfinite(v).all()
            or v[N:].view(torch.int32).any()
        ):
            raise ValueError("invalid checkpoint")
    if digest(*seq) != expected:
        raise ValueError("state digest")
    print("PREVIOUS", expected, flush=True)
    return seq


def front(rt, n, make, *, cores=None, resident=None):
    record = {}
    dc = rt.chips(
        joined(
            rt, n, record=record, factory=make, computed_cores=cores, resident=resident
        )
    ).contiguous()
    if len(record) != 10 or not words(dc, capture(n, factory=make)["dcore"])[0].all():
        raise ValueError("front")
    record["dcore"] = dc
    return record


def save(path, record):
    if path.exists():
        raise FileExistsError(path)
    save_file(record, path)
    print("FILE", path.name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    w, _, _ = read_state(args.previous, FIRST)
    rt = open_device()
    try:
        save(args.folder / "front.safetensors", front(rt, 2, factory_for(w)))
    finally:
        rt.close()
