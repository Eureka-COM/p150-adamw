"""Replay AdamW arithmetic on another CPU with saved WSL weights and gradients."""

import argparse
import platform
from pathlib import Path

import torch
from safetensors.torch import load_file


def mismatches(x, y):
    if x.dtype != torch.float32 or y.dtype != x.dtype or x.shape != y.shape:
        raise ValueError("layout")
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ValueError("nonfinite")
    return int((x.view(torch.int32) != y.view(torch.int32)).sum())


def replay(logs, case):
    folder = logs / "records" / str(case)
    (path,) = folder.glob("g319-effect*/result.safetensors")
    data = load_file(path)
    transcript = Path(__file__).with_name("step19.log").read_text().splitlines()
    start = next(i for i, s in enumerate(transcript) if s.startswith(f"DCORE {case} "))
    end = transcript.index(f"DONE STEP {case}")
    spans = [
        tuple(map(int, s.split()[4:6]))
        for s in transcript[start:end]
        if s.startswith("PARAM from_tt w ")
    ]
    if (
        len(spans) != 21
        or spans[0][0] != 0
        or spans[-1][1] != 199976
        or any(i >= j or (k and spans[k - 1][1] != i) for k, (i, j) in enumerate(spans))
    ):
        raise ValueError("layout")
    params = [torch.nn.Parameter(data["initial"][i:j].clone()) for i, j in spans]
    opt = torch.optim.AdamW(
        params,
        lr=5e-4,
        betas=(0.9, 0.99),
        eps=1e-6,
        weight_decay=0.01,
        foreach=False,
        fused=False,
    )
    for p, (i, j) in zip(params, spans, strict=True):
        p.grad = data["g"][i:j].clone()
    opt.step()
    for k, name in (("m", "exp_avg"), ("v", "exp_avg_sq")):
        if mismatches(
            torch.cat([opt.state[p][name] for p in params]), data[k][:199976]
        ):
            raise ValueError(k)
    weight = torch.cat([p.detach() for p in params])
    roots = torch.cat([opt.state[p]["exp_avg_sq"].sqrt() for p in params])
    for name, x, key in (
        ("root.tt", roots, "tt_sqrt"),
        ("weight.tt", weight, "tt_weight"),
        ("weight.wsl", weight, "cpu_w"),
    ):
        print("DIFFER", case, name, mismatches(x, data[key][:199976]), 199976)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("logs", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    print("PLATFORM", platform.machine(), torch.__version__, torch.get_num_threads())
    for n in (1, 2):
        replay(args.logs, n)
