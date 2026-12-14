"""Tiny FP32 linear model with four distinct, deterministic regression batches."""

import os
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file, save_file


def inputs():
    rng = torch.Generator().manual_seed(150)
    return [(torch.randn(32, 32, generator=rng), torch.randn(32, 64, generator=rng))
            for _ in range(4)]


def setup(device):
    torch.manual_seed(151)
    model = torch.nn.Linear(32, 64).to(device)
    return model, torch.optim.AdamW(model.parameters(), lr=5e-4, eps=1e-8, foreach=False, fused=False)


def snapshot(model, opt, loss, cursor):
    row = {"loss": loss.detach().cpu().clone(), "next_batch": torch.tensor(cursor)}
    for name, p in model.named_parameters():
        row[name] = p.detach().cpu().clone()
        for field in ("step", "exp_avg", "exp_avg_sq"):
            row[name + "." + field] = opt.state[p][field].detach().cpu().clone()
    if len(row) != 10 or not all(torch.isfinite(t).all() for t in row.values()):
        raise ValueError("invalid training state")
    return row


def restore(model, opt, row):
    if row["next_batch"].item() != 2:
        raise ValueError("invalid next_batch")
    for name, p in model.named_parameters():
        if row[name + ".step"].item() != 2:
            raise ValueError("invalid step")
        with torch.no_grad():
            p.copy_(row[name])
        for key in ("step", "exp_avg", "exp_avg_sq"):
            t = row[name + "." + key]
            if key != "step" and t.shape != p.shape:
                raise ValueError(key)
            opt.state[p][key] = t.clone().to("cpu" if key == "step" else p.device)
    torch.testing.assert_close(snapshot(model, opt, row["loss"], 2), row, atol=0, rtol=0)
    return int(row["next_batch"])


def step(model, opt, sample, i):
    device = model.weight.device
    x, y = (t.to(device) for t in sample)
    opt.zero_grad(set_to_none=True)
    loss = (model(x) - y).square().mean()
    loss.backward()
    opt.step()
    assert all(opt.state[p][k].device == device for p in model.parameters()
               for k in ("exp_avg", "exp_avg_sq"))
    return snapshot(model, opt, loss, i)


def run(device, folder, mode):
    if mode not in ("full", "resume"):
        raise ValueError(mode)
    net, opt = setup(device)
    ref, cpu_opt = setup("cpu")
    batches = inputs()
    start = restore(net, opt, load_file(folder / "batch-2.safetensors")) if mode == "resume" else 0
    for i, sample in enumerate(batches, 1):
        if i <= start:
            continue
        actual = step(net, opt, sample, i)
        path = folder / f"batch-{i}.safetensors"
        if mode == "resume":
            torch.testing.assert_close(actual, load_file(path), rtol=0, atol=0)
            print("RESULT exact", i, len(actual))
        else:
            expected = step(ref, cpu_opt, sample, i)
            for key, t in actual.items():
                other = expected[key]
                if key == "next_batch" or key.endswith(".step"):
                    torch.testing.assert_close(t, other, rtol=0, atol=0)
                    continue
                err = float((t - other).norm() / other.norm().clamp_min(1e-12))
                print("RESULT batch", i, key, err)
                assert err <= (0.01 if key == "loss" else 0.02)
            if i >= 2:
                save_file(actual, path)
    print("PASS batches", mode, len(batches)-start)


if __name__ == "__main__":
    import torch_xla
    import torch_xla.debug.metrics as metrics
    import torch_xla.runtime as xr

    if not os.getenv("TT_METAL_SIMULATOR") or os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("sim only")
    xr.set_device_type("TT")
    dev = torch_xla.device()
    assert xr.device_type() == "TT"
    metrics.clear_all()
    run(dev, Path(os.environ["STUDY_DIR"]), sys.argv[1])
    print("FALLBACK", metrics.executed_fallback_ops())
