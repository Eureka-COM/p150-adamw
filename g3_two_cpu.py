"""Consecutive CPU AdamW steps on the first MosaicBlock."""

import torch
from torch.nn import functional as F

from g3_gradient import _flatten, stack_study


def cases(steps=2, *, with_loss=False):
    """Yield independent padded snapshots before and after each real update."""
    with torch.random.fork_rng(devices=[]):
        layers, ctx, x = stack_study.build(None)
    layer = layers[0]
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

    def pack(tensors):
        flat = torch.cat([t.detach().flatten() for t in tensors])
        return F.pad(flat, (0, -flat.numel() % 1024))

    def moment(key):
        return pack(opt.state[p][key] for p in params)

    if not 1 <= steps <= 100:
        raise ValueError("step count")
    for step in range(1, steps + 1):
        inputs, target = stack_study.batch(x, step)
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            prediction = layer(inputs.detach().requires_grad_(), ctx)
            loss = F.mse_loss(prediction, target)
        loss.backward()
        w, g, spans = _flatten(layer)
        if step == 1:
            m, v = torch.zeros_like(w), torch.zeros_like(w)
        else:
            m, v = moment("exp_avg"), moment("exp_avg_sq")
        opt.step()
        if any(opt.state[p]["step"].item() != step for p in params):
            raise ValueError("unexpected AdamW step")
        after = {
            "w": pack(params),
            "m": moment("exp_avg"),
            "v": moment("exp_avg_sq"),
        }
        row = (step, w, m, v, g, spans, after)
        yield (*row, loss.detach()) if with_loss else row
