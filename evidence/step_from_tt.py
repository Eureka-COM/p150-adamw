"""One fresh AdamW update from the simulator's 21 gradient tensors."""

import argparse
import hashlib
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from g3_gradient import _flatten, stack_study, words
from g3_update import PADDED, N, bridge_root, compare, finish_first, first_moments

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p150-pytorch"))
from norm_bits import root
from norm_default import compute
from save_core import open_device, verify


def require(label, a, b):
    same, first = words(a, b)
    print("EXACT", label, int(same.sum()), same.numel(), first, flush=True)
    if not same.all():
        raise ValueError(label)


def combine(layer, front, back, n):
    observed = unpack_gradients(layer, front, back)
    print("DCORE", n, verify(front["dcore"], n))
    return observed


def unpack_gradients(layer, front, back):
    """Check names and shapes. Caller must separately verify the batch and source."""
    names = dict(layer.named_parameters())
    if (len(names), sum(p.numel() for p in names.values())) != (21, N):
        raise ValueError("unexpected model")
    head = {
        "ffn_norm.weight",
        *(f"feed_forward.w{i}.weight" for i in (1, 2, 3)),
        *(
            f"{m}_memory.{k}"
            for m in ("short", "long")
            for k in ("value_scale", "proj_out.weight")
        ),
    }
    tail = names.keys() - head - {"attention_norm.weight"}
    if set(front) != head | {"skip", "output", "dcore"} or set(back) != tail | {"dh"}:
        raise ValueError("inventory")
    for name, tensor in (front | back).items():
        if name == "dcore":
            shape = (1, 2, 64, 128)
        elif name in ("skip", "output", "dh"):
            shape = (1, 1, 64, 128)
        else:
            param = names[name]
            if name.startswith("feed_forward"):
                shape = (1, 1, *param.shape)
            elif name == "ffn_norm.weight":
                shape = (1, 1, 1, 128)
            elif name.endswith("proj_out.weight"):
                shape = (1, *param.shape)
            elif name.endswith("value_scale"):
                shape = (4,)
            elif name.endswith(".weight"):
                shape = (1, 1, *param.shape)
            else:
                shape = (1, 4, 1, 1)
        if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError(name)
        if tuple(tensor.shape) != shape:
            raise ValueError(name)
    return {
        k: (front if k in head else back)[k].reshape_as(names[k]) for k in head | tail
    }


def reference(n):
    net, ctx, x = stack_study.build(None)
    layer = net[0]
    data, target = stack_study.batch(x, n)
    data.requires_grad_()
    opt = torch.optim.AdamW(
        layer.parameters(),
        lr=5e-4,
        betas=(0.9, 0.99),
        eps=1e-6,
        weight_decay=0.01,
        foreach=False,
        fused=False,
    )
    out = layer(data, ctx)
    loss = F.mse_loss(out, target)
    loss.backward()
    w, g, spans = _flatten(layer)
    opt.step()

    def pack(seq):
        return F.pad(torch.cat([v.detach().flatten() for v in seq]), (0, PADDED - N))

    params = list(layer.parameters())
    if not all(opt.state[p]["step"].item() == 1 for p in params):
        raise ValueError("step")
    states = {
        "w": pack(params),
        "m": pack(opt.state[p]["exp_avg"] for p in params),
        "v": pack(opt.state[p]["exp_avg_sq"] for p in params),
    }
    return out.detach(), loss.detach(), data.grad, w, g, spans, states


def update(rt, w, g, spans, states):
    tt = rt.ttnn.tt

    def put(x):
        return rt.rep(x.expand(PADDED).contiguous().reshape(1, 1, 448, 448))

    def read(x):
        return rt.chips(x).flatten().clone()

    tw, tg = put(w), put(g)
    require("upload.w", read(tw), w)
    require("upload.g", read(tg), g)
    m, v = first_moments(tg)
    host_v = read(v)
    host_root = bridge_root(host_v, spans)
    zero = tt.eq(v, 0.0)
    raw = tt.where(zero, v, root(tt, tt.where(zero, 1.0, v)))
    _, candidate = finish_first(tt, put, tw, m, raw)
    tt_root, tt_weight = read(raw), read(candidate)
    for label, a, b in (
        ("tt_sqrt", tt_root, host_root),
        ("tt_weight", tt_weight, states["w"]),
    ):
        eq, first = words(a[:N], b[:N])
        print("CONTROL", label, int(eq.sum()), N, first)
    _, result = finish_first(tt, put, tw, m, put(host_root))
    values = {"w": read(result), "m": read(m), "v": host_v}
    if not compare("from_tt", values, states, spans):
        raise ValueError("update")
    for value in values.values():
        if value[N:].view(torch.int32).any():
            raise ValueError("padding")
    print(
        "STATE",
        hashlib.sha256(
            b"".join(x.numpy().tobytes() for x in values.values())
        ).hexdigest(),
    )
    return values, tt_root, tt_weight


def run(rt, n, front, back):
    net, _, x = stack_study.build(None)
    layer = net[0]
    data, target = stack_study.batch(x, n)
    observed = combine(layer, front, back, n)
    norm = compute(
        rt,
        rt.rep(data.unsqueeze(1)),
        rt.rep(layer.attention_norm.weight.detach().reshape(1, 1, 1, 128)),
        rt.rep(back["dh"]),
        skip=rt.rep(front["skip"]),
    )
    observed["attention_norm.weight"] = rt.chips(norm["dw"]).reshape(128)
    for k, p in layer.named_parameters():
        p.grad = observed[k]
    w, g, spans = _flatten(layer)
    # Build the target model only after assembling every observed gradient.
    out, loss, dx, ref_w, ref_g, ref_spans, states = reference(n)
    if spans != ref_spans:
        raise ValueError("layout")
    require("output", front["output"].squeeze(1), out)
    require("loss", F.mse_loss(front["output"].squeeze(1), target), loss)
    observed_dx = rt.chips(norm["dx"]).squeeze(1)
    require("dx", observed_dx, dx)
    require("initial", w, ref_w)
    for key, start, end in spans:
        require(key, g[start:end], ref_g[start:end])
    print("GRADIENT", n, N, hashlib.sha256(g[:N].numpy().tobytes()).hexdigest())
    values, tt_root, tt_weight = update(rt, w, g, spans, states)
    print("DONE STEP", n)
    return {
        "initial": w,
        "g": g,
        "dx": observed_dx,
        **values,
        "cpu_g": ref_g,
        "cpu_dx": dx,
        **{"cpu_" + k: v for k, v in states.items()},
        "tt_sqrt": tt_root,
        "tt_weight": tt_weight,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("n", type=int, choices=(1, 2))
    cli.add_argument("front", type=Path)
    cli.add_argument("back", type=Path)
    args = cli.parse_args()
    device = open_device()
    try:
        for f in (args.front, args.back):
            print("SOURCE", f.name, hashlib.sha256(f.read_bytes()).hexdigest())
        run(device, args.n, load_file(args.front), load_file(args.back))
    finally:
        device.close()
