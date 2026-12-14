"""Determine whether a single rounded exponential is a portable CPU target."""

import argparse
from pathlib import Path

import torch

from live_batch import open_device, save
from live_reverse import source
from sweep_read import expf

# isort: split
from arm_gate import sigmoid

from step_from_tt import words


def compare(label, x, y):
    eq, first = words(x, y)
    print("CONTEXT", label, int(eq.sum()), eq.numel(), first, flush=True)


def run(inputs, folder):
    data = source(inputs)
    x = data["input"].flatten()
    y = data["target"].flatten()
    exact = x.double().exp().float()
    compare("fp64", exact, y)
    compare("precise", data["precise"].flatten(), exact)
    compare("libm", torch.tensor([expf(float(t)) for t in x]), y)
    for n in (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 51200):
        z = torch.cat([part.exp() for part in x.split(n)])
        compare("torch." + str(n), z, y)
    # Fixed random sequence and three immediate neighbours at each rounding boundary.
    rng = torch.Generator().manual_seed(20261214)
    u = torch.rand(32768, generator=rng) * 9 - 4.5
    boundaries = (torch.arange(-207, 208).float() + 0.5) * (0.6931471805599453 / 32)
    triplet = torch.stack(
        [
            boundaries.nextafter(torch.full_like(boundaries, side))
            for side in (-10.0, 10.0)
        ]
        + [boundaries]
    )
    u[: triplet.numel()] = triplet.flatten()
    u = u.reshape(1, 1, 512, 64)
    # Force a strided, four-wide read like the original G3 gate.
    padded = torch.zeros(128, 64, 132)
    padded[..., 128:] = u.view(128, 64, 4)
    expected = torch.cat(
        [piece[..., 128:].sigmoid() for piece in padded.split(1)]
    ).reshape_as(u)
    rt = open_device()
    try:
        actual = rt.chips(sigmoid(rt, rt.rep(u))).contiguous()
        compare("new_inputs", actual, expected)
        save(
            folder / "grid.safetensors", {"x": u, "target": expected, "actual": actual}
        )
    finally:
        rt.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("previous", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("inputs", type=Path)
    args = cli.parse_args()
    run(args.inputs, args.folder)
