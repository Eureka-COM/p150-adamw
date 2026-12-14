"""G2: fixed-gradient AdamW with a strict 2+2 restart."""

import torch

SETTINGS = dict(
    lr=0.01, betas=(0.9, 0.99), eps=1e-6, weight_decay=0.05, foreach=False, fused=False
)


def inputs():
    gen = torch.Generator().manual_seed(150)
    return {
        "initial": torch.randn(32, 64, generator=gen),
        "grads": torch.randn(4, 32, 64, generator=gen),
    }


def run(data, resume=None, stop=4):
    p = torch.nn.Parameter(data["initial"].clone())
    opt = torch.optim.AdamW([p], **SETTINGS)
    start = 0
    if resume is not None:
        if set(resume) != {"2.weight", "2.exp_avg", "2.exp_avg_sq", "2.step"}:
            raise ValueError("incomplete checkpoint")
        if resume["2.step"].item() != 2:
            raise ValueError("wrong step")
        for k, v in resume.items():
            if (
                not torch.isfinite(v).all()
                or v.dtype != p.dtype
                or v.shape != (() if k == "2.step" else p.shape)
            ):
                raise ValueError(k)
        with torch.no_grad():
            p.copy_(resume["2.weight"])
        opt.state[p] = {k[2:]: v.clone() for k, v in resume.items() if k != "2.weight"}
        start = 2
    result = {}
    for i in range(start, stop):
        p.grad = data["grads"][i].clone()
        opt.step()
        result[f"{i + 1}.weight"] = p.detach().clone()
        for k, v in opt.state[p].items():
            result[f"{i + 1}.{k}"] = v.clone()
    return result


def expected(data):
    return run(data)
