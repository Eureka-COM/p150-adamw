"""Replay fixed G2 on TT-XLA in two separate invocations, full then resume."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from cpu_case import SETTINGS
from safetensors.torch import load_file, save_file

KEYS = ("weight", "exp_avg", "exp_avg_sq")
SHAPE = (32, 64)


def read_fixture(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    if tuple(manifest[k] for k in ("case_id", "group", "purpose", "backend")) != (
        "adamw",
        "G2",
        "preflight",
        "cpu",
    ):
        raise ValueError("wrong fixture")
    values = []
    for name in ("inputs.safetensors", "expected.safetensors"):
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"][name]:
            raise ValueError(name)
        values.append(load_file(str(path)))
    inputs, target = values
    if (
        set(inputs) != {"initial", "grads"}
        or inputs["initial"].shape != SHAPE
        or inputs["grads"].shape != (4, *SHAPE)
    ):
        raise ValueError("invalid fixed gradients")
    if set(target) != {f"{i}.{k}" for i in range(1, 5) for k in (*KEYS, "step")}:
        raise ValueError("unexpected targets")
    for t in (*inputs.values(), *target.values()):
        if t.dtype != torch.float32 or not torch.isfinite(t).all():
            raise ValueError("invalid CPU reference")
    return inputs, target


class Step(torch.nn.Module):
    def forward(self, w, m, v, g, c1, c2):
        b1, b2 = SETTINGS["betas"]
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        lr = SETTINGS["lr"]
        w = (1 - lr * SETTINGS["weight_decay"]) * w - lr * (m / c1) / (
            torch.sqrt(v / c2) + SETTINGS["eps"]
        )
        return w, m, v


def run(mode, folder, checkpoint):
    if (
        not os.environ.get("TT_METAL_SIMULATOR")
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise RuntimeError("requires simulator with CUDA hidden")
    import torch_xla
    import torch_xla.runtime as xr

    inputs, target = read_fixture(folder)
    xr.set_device_type("TT")
    device = torch_xla.device()
    if xr.device_type() != "TT":
        raise RuntimeError("missing TT")
    step = Step().to(device)
    step.compile(backend="tt", fullgraph=True)
    w = inputs["initial"]
    if mode == "full":
        checkpoint.mkdir()
        start = 1
        state = [w, torch.zeros_like(w), torch.zeros_like(w)]
    else:
        saved = load_file(str(checkpoint / "step2.safetensors"))
        if (
            set(saved) != {*KEYS, "step"}
            or saved["step"].ndim
            or saved["step"].item() != 2
        ):
            raise ValueError("invalid step-2 checkpoint")
        state = [saved[k] for k in KEYS]
        start = 3
    if any(
        t.shape != SHAPE or t.dtype != torch.float32 or not torch.isfinite(t).all()
        for t in state
    ):
        raise ValueError("invalid optimizer tensor")
    state = [t.to(device) for t in state]
    for i in range(start, 5):
        correction = [
            torch.tensor([1 - b**i], device=device) for b in SETTINGS["betas"]
        ]
        state = step(*state, inputs["grads"][i - 1].to(device), *correction)
        if any(t.device != device for t in state):
            raise RuntimeError("unexpected output device")
        row = {k: t.cpu().clone() for k, t in zip(KEYS, state, strict=True)}
        row["step"] = torch.tensor(float(i))
        for k, t in row.items():
            ref = target[f"{i}.{k}"]
            if (
                t.shape != ref.shape
                or t.dtype != ref.dtype
                or not torch.isfinite(t).all()
            ):
                raise ValueError(k)
            rel = float((t - ref).norm() / ref.norm().clamp_min(1e-12))
            print(json.dumps(dict(mode=mode, step=i, tensor=k, rel_l2=rel)), flush=True)
            if not rel <= (0 if k == "step" else 0.02):
                raise ValueError(k)
        path = checkpoint / f"step{i}.safetensors"
        if mode == "full" and i >= 2:
            save_file(row, str(path))
        if mode == "resume":
            direct = load_file(str(path))
            torch.testing.assert_close(row, direct, rtol=0, atol=0)
    print("PASS TT-XLA", mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("full", "resume"))
    p.add_argument("folder", type=Path)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    run(args.mode, args.folder, args.checkpoint)
