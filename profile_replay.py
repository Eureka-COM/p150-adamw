"""CPU-only AdamW. Recompute the two historical first steps with fixed gradients."""

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.utils._python_dispatch import TorchDispatchMode

from audit_live import N, digest, same, sha, spans

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent / "p150-kernels"
sys.path.insert(0, str(KERNELS))
from sqrt_profile import Profile

CASES = (
    (
        "1/g319-effect1-130159",
        "39213d29934606b89b940265d7400f5d36118f8c2aca1be4315afaf41e0a6eb0",
    ),
    (
        "2/g319-effect2-130214",
        "662253d335422632b4256169a42d055980223d4e9f258ee943be39010edd6a51",
    ),
)


class Swap(TorchDispatchMode):
    def __init__(self, profile):
        super().__init__()
        self.profile = profile
        self.roots = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.sqrt.default:
            root = self.profile.apply(args[0])
            self.roots.append(root.clone())
            return root
        return func(*args, **(kwargs or {}))


def replay(record, profile):
    parameters = []
    for i, j in spans().values():
        p = torch.nn.Parameter(record["initial"][i:j].clone())
        p.grad = record["g"][i:j].clone()
        parameters.append(p)
    opt = torch.optim.AdamW(
        parameters,
        lr=5e-4,
        betas=(0.9, 0.99),
        eps=1e-6,
        weight_decay=0.01,
        foreach=False,
        fused=False,
    )
    with Swap(profile) as mode:
        opt.step()
    if len(mode.roots) != 21 or any(
        opt.state[p]["step"].item() != 1 for p in parameters
    ):
        raise ValueError("coverage")

    def field(key):
        return torch.cat([opt.state[p][key] for p in parameters])

    return {
        "w": torch.cat(parameters).detach(),
        "m": field("exp_avg"),
        "v": field("exp_avg_sq"),
    }, torch.cat(mode.roots)


def run(logs):
    profile = Profile((KERNELS / "wsl_sqrt26.bin").read_bytes())
    for n, (name, stamp) in enumerate(CASES, 1):
        path = logs / "records" / name / "result.safetensors"
        if sha(path) != stamp:
            raise ValueError("historical archive")
        record = load_file(path)
        data, root = replay(record, profile)
        for k, value in data.items():
            same(value, record["cpu_" + k][:N], k)
            print("EXACT", n, k, N, digest(value))
        print("ROOT", n, N, digest(root))
        print(
            "CONTROL",
            n,
            int(
                (
                    record["tt_sqrt"][:N].view(torch.int32) != root.view(torch.int32)
                ).sum()
            ),
            int(
                (
                    record["tt_weight"][:N].view(torch.int32)
                    != data["w"].view(torch.int32)
                ).sum()
            ),
        )
    print("PASS CPU PROFILE")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path)
    torch.set_num_threads(1)
    run(p.parse_args().logs)
