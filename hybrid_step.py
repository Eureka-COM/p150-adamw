"""One fixed G3 hybrid forward -> CPU recompute backward -> TT AdamW with CPU sqrt."""

import argparse
import os
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from g3_gradient import _flatten, stack_study, words
from g3_update import PADDED, bridge_root, compare, finish_first, first_moments


def require(name, x, y):
    same, first = words(x, y)
    print("CHECK", name, int(same.sum()), same.numel(), first, flush=True)
    if not same.all():
        raise ValueError(name)


def backward(observed):
    # The upstream MSE gradient comes from the saved TT/CPU forward. The
    # Jacobian-vector product is entirely CPU and recomputes the block.
    net, ctx, x = stack_study.build(None)
    layer = net[0]
    x = x.detach().requires_grad_()
    _, target = stack_study.batch(x.detach(), 1)
    live = observed.detach().requires_grad_()
    loss = F.mse_loss(live, target)
    (upstream,) = torch.autograd.grad(loss, live)
    replay = layer(x, ctx)
    require("forward", observed, replay.detach())
    replay.backward(upstream)
    w, g, spans = _flatten(layer)
    # Separate ordinary CPU training step without injected outputs.
    control, ctx2, x2 = stack_study.build(None)
    x2 = x2.detach().requires_grad_()
    ref = control[0]
    params = list(ref.parameters())
    opt = torch.optim.AdamW(
        params,
        lr=0.0005,
        weight_decay=0.01,
        betas=(0.9, 0.99),
        eps=1e-6,
        foreach=False,
        fused=False,
    )
    ref_loss = F.mse_loss(ref(x2, ctx2), target)
    ref_loss.backward()
    require("loss", loss.detach(), ref_loss.detach())
    require("dx", x.grad, x2.grad)
    w2, g2, spans2 = _flatten(ref)
    if spans != spans2:
        raise ValueError("parameter registration")
    require("init", w, w2)
    require("all_gradients", g, g2)
    for name, i, j in spans:
        require(name, g[i:j], g2[i:j])
    opt.step()
    if any(opt.state[p]["step"].item() != 1 for p in params):
        raise ValueError("CPU step")

    def join(tensors):
        return F.pad(
            torch.cat([x.detach().reshape(-1) for x in tensors]),
            (0, PADDED - spans[-1][2]),
        )

    gold = {
        "w": join(params),
        "m": join([opt.state[p]["exp_avg"] for p in params]),
        "v": join([opt.state[p]["exp_avg_sq"] for p in params]),
    }
    return w, g, spans, gold


def step(observed):
    import ttnn as tt

    w, g, spans, gold = backward(observed)
    device = tt.open_device(device_id=0)
    try:

        def put(x):
            return tt.from_torch(
                x.expand(PADDED).contiguous().reshape(1, 1, 448, 448),
                dtype=tt.float32,
                layout=tt.TILE_LAYOUT,
                device=device,
            )

        tw, tg = put(w), put(g)
        require("upload_w", tt.to_torch(tw).flatten(), w)
        require("upload_g", tt.to_torch(tg).flatten(), g)
        m, v = first_moments(tg)
        host = bridge_root(tt.to_torch(v).flatten(), spans)
        _, result = finish_first(tt, put, tw, m, put(host))
        actual = {
            k: tt.to_torch(t).flatten().clone()
            for k, t in (("w", result), ("m", m), ("v", v))
        }
    finally:
        tt.close_device(device)
    if not compare("step", actual, gold, spans):
        raise ValueError("state mismatch")
    print("DONE hybrid step 1", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if (
        not os.getenv("TT_METAL_SIMULATOR", "").endswith("/libttsim_bh.so")
        or os.getenv("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise RuntimeError("1chip only")
    result = load_file(args.output)
    if (
        list(result) != ["output"]
        or result["output"].shape != (1, 64, 128)
        or result["output"].dtype != torch.float32
    ):
        raise ValueError("bad hybrid output")
    step(result["output"])
