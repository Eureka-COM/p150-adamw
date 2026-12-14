"""CPU forward/backward with AdamW state kept on Blackhole ttsim across real batches."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save
from torch.nn import functional as F

from g3_gradient import _flatten, stack_study, words
from g3_two_cpu import cases
from g3_update import PADDED, N, bridge_root, compare
from mojo_update import compensated_mac, quotient

from edge_refine import refined_mac  # isort: skip


def model_step(layer, x, ctx, i):
    layer.zero_grad(set_to_none=True)
    a, target = stack_study.batch(x, i)
    prediction = layer(a.detach().requires_grad_(), ctx)
    loss = F.mse_loss(prediction, target)
    loss.backward()
    return (*_flatten(layer), loss.detach())


def install(layer, spans, w):
    params = list(layer.named_parameters())
    if len(params) != len(spans) or len(spans) != 21 or w.shape != (PADDED,):
        raise ValueError("layout")
    cursor = 0
    for (name, p), (actual, i, j) in zip(params, spans, strict=True):
        if name != actual or i != cursor or j - i != p.numel():
            raise ValueError("layout")
        cursor = j
    if cursor != N or not torch.isfinite(w).all() or w[N:].view(torch.int32).any():
        raise ValueError("state")
    with torch.no_grad():
        for (_, p), (_, start, end) in zip(params, spans, strict=True):
            p.copy_(w[start:end].view_as(p))


def check(label, a, b):
    same, first = words(a, b)
    if not same.all():
        raise ValueError(f"{label}: {first}")


KEYS = ("w", "m", "v")


def metadata(step, spans):
    return {
        "format": "g3-fp32-adamw-v1",
        "step": str(step),
        "layout": json.dumps(spans),
        "batch": "roll-i-1/seed-150+i",
    }


def validate_state(state):
    if set(state) != set(KEYS):
        raise ValueError("fields")
    for key, value in state.items():
        if (
            value.dtype != torch.float32
            or value.shape != (PADDED,)
            or not torch.isfinite(value).all()
            or value[N:].view(torch.int32).any()
        ):
            raise ValueError(key)


def save_state(path, step, spans, state):
    validate_state(state)
    with path.open("xb") as f:
        f.write(save(state, metadata=metadata(step, spans)))


def load_state(path, step, spans):
    with safe_open(path, framework="pt", device="cpu") as f:
        if f.metadata() != metadata(step, spans):
            raise ValueError("checkpoint contract")
        state = {key: f.get_tensor(key) for key in f.keys()}  # noqa: SIM118 - safe_open has no iterator
    validate_state(state)
    return state


def digest(*tensors):
    h = hashlib.sha256()
    for x in tensors:
        h.update(x.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(steps, at=50, checkpoint=None, resume=None, simple=False):
    if (
        not 1 <= steps <= 100
        or (checkpoint and resume)
        or ((checkpoint or resume) and not 1 <= at < steps)
    ):
        raise ValueError("steps or checkpoint")
    if (
        not os.getenv("TT_METAL_SIMULATOR", "").endswith("/libttsim_bh.so")
        or os.getenv("CUDA_VISIBLE_DEVICES") != ""
    ):
        raise RuntimeError("simulator only")
    import ttnn as tt

    net, ctx, x = stack_study.build(None)
    layer = net[0]
    device = tt.open_device(device_id=0)

    def put(x):
        return tt.from_torch(
            x.expand(PADDED).contiguous().view(1, 1, 448, 448),
            dtype=tt.float32,
            layout=tt.TILE_LAYOUT,
            device=device,
        )

    def read(x):
        return tt.to_torch(x).reshape(-1).clone()

    def const(c):
        return put(torch.tensor(c, dtype=torch.float32))

    nonce = os.environ.get("G3_AUDIT_NONCE")
    if nonce:
        role = "resume" if resume else "checkpoint"
        print(
            "PROCESS",
            role,
            nonce,
            os.getpid(),
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            flush=True,
        )
    print("SECOND_MOMENT", "simple" if simple else "refined", flush=True)
    prev = {}
    try:
        for step, w, m, v, g, spans, after, ref_loss in cases(steps, with_loss=True):
            # Advance only the independent audit reference through the saved prefix.
            if resume and step <= at:
                continue
            if resume and step == at + 1:
                prev = load_state(resume, at, spans)
                tw, tm, tv = (put(prev[key]) for key in KEYS)
                for key, value in zip(KEYS, (tw, tm, tv), strict=True):
                    check("reload " + key, read(value), prev[key])
                print("RELOADED", at, digest(*(prev[k] for k in KEYS)), flush=True)
            print("BEGIN", step, flush=True)
            if step > 1:
                install(layer, spans, prev["w"])
                for key, prior in zip(("w", "m", "v"), (w, m, v), strict=True):
                    check(key, prev[key][:N], prior[:N])
            live_w, live_g, names, loss = model_step(layer, x, ctx, step)
            check("loss", loss, ref_loss)
            if names != spans:
                raise ValueError("name change")
            check("w", live_w, w)
            check("gradient", live_g, g)
            if step == 1:
                tw, tm, tv = put(live_w), const(0.0), const(0.0)
                check("initial", read(tw), live_w)
            tg = put(live_g)
            check("upload", read(tg), live_g)
            # CPU scalar convention, torch.lerp and addcmul orders.
            next_m = compensated_mac(const(1 - 0.9), tg - tm, tm)
            v_args = (tg * (1 - 0.99), tg, tv * 0.99)
            next_v = compensated_mac(*v_args) if simple else refined_mac(tt, *v_args)
            host_v = read(next_v)
            roots = bridge_root(host_v, names)
            den = quotient(tt, put(roots), const((1 - 0.99**step) ** 0.5)) + 1e-6
            tw = tw * (1.0 - 0.0005 * 0.01) + quotient(
                tt, next_m * (-0.0005 / (1 - 0.9**step)), den
            )
            tm, tv = next_m, next_v
            prev = {"w": read(tw), "m": read(tm), "v": host_v}
            validate_state(prev)
            if not compare(f"update{step}", prev, after, spans):
                raise ValueError(f"mismatch at {step}")
            fingerprint = digest(loss, live_g, *(prev[k] for k in KEYS))
            print(
                "MATCH",
                step,
                format(loss.view(torch.int32).item(), "08x"),
                N,
                fingerprint,
                flush=True,
            )
            if nonce:
                tag = hashlib.sha256(
                    f"{nonce}/{step}/{fingerprint}".encode()
                ).hexdigest()
                print("RUN_STEP", step, tag, flush=True)
            if checkpoint and step == at:
                save_state(checkpoint, at, spans, prev)
                print("SAVED", at, digest(*(prev[k] for k in KEYS)), flush=True)
        print("DONE real steps", steps - (at if resume else 0), flush=True)
    finally:
        tt.close_device(device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2)
    p.add_argument(
        "--simple",
        action="store_true",
        help="negative control: omit midpoint correction on v",
    )
    p.add_argument("--at", type=int, default=50)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--resume", type=Path)
    run(**vars(p.parse_args()))
