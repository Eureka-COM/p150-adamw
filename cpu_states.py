"""Generate an offline 100-update witness with PyTorch only, on the WSL CPU."""

import hashlib
import struct

import torch
from torch.nn import functional as F

from g3_gradient import stack_study


def digest(*values):
    h = hashlib.sha256()
    for value in values:
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def run():
    torch.set_num_threads(1)
    layers, ctx, x = stack_study.build(None)
    layer = layers[0]
    params = list(layer.parameters())
    opt = torch.optim.AdamW(
        params,
        lr=0.0005,
        betas=(0.9, 0.99),
        eps=1e-6,
        weight_decay=0.01,
        foreach=False,
        fused=False,
    )

    def pack(values):
        vec = torch.cat([v.detach().flatten() for v in values])
        if (
            vec.numel() != 199976
            or not torch.isfinite(vec).all()
            or vec.dtype != torch.float32
        ):
            raise ValueError("invalid state")
        return F.pad(vec, (0, 728))

    for n in range(1, 101):
        inputs, target = stack_study.batch(x, n)
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(layer(inputs.detach().requires_grad_(), ctx), target)
        loss.backward()
        g = pack(p.grad for p in params)
        opt.step()
        w = pack(params)
        m, v = [
            pack(opt.state[p][key] for p in params) for key in ("exp_avg", "exp_avg_sq")
        ]
        if not torch.isfinite(loss) or any(
            opt.state[p]["step"].item() != n for p in params
        ):
            raise ValueError(n)
        print(
            "MATCH",
            n,
            struct.pack(">f", loss.item()).hex(),
            199976,
            digest(loss, g, w, m, v),
        )
        print("STATE", n, digest(w, m, v), flush=True)


if __name__ == "__main__":
    run()
