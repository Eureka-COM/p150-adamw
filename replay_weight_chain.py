"""Carry TT weights through the next RMSNorm for all 99 archived transitions."""

import argparse
from pathlib import Path

import torch

from audit_live import digest
from live_batch import open_device, stack_study
from probe_weights import expected
from replay_packed import run
from step_from_tt import require
from weight_views import Weights

# isort: split
from hybrid_block import norm


def prepare(rt, carry, n, w):
    mode, source = carry.for_forward(rt, n, w)
    if n > 1 and (mode != "carry" or source is not carry.buffers[0]):
        raise ValueError("stale state")
    views = Weights(rt, n, source, w, mode)
    layers, _, x = stack_study.build(None)
    data, _ = stack_study.batch(x, n)
    for key, t in expected(w).items():
        device = views.take(rt, key, t)
        if key == "attention_norm.weight":
            actual = rt.chips(
                norm(rt, rt.rep(data.unsqueeze(1)), None, device_weight=device)
            ).squeeze(1)
            layer = layers[0].attention_norm
            with torch.no_grad():
                layer.weight.copy_(t.flatten())
                require("next_norm", actual, layer(data))
            print("NEXT NORM", n, digest(actual), flush=True)
        if (
            key in ("attention_norm.weight", "ffn_norm.weight")
            and views.again(rt, key) is not device
        ):
            raise ValueError("identity")
    views.finish()


def combined_prepare(rt, carry, n, w):
    from device_fill import FillLog

    rt.g3_fill = FillLog(rt, n, "device")
    prepare(rt, carry, n, w)
    rt.g3_fill.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--combined", action="store_true")
    args = parser.parse_args()
    rt = open_device()
    try:
        run(
            rt,
            args.base,
            prepare=combined_prepare if args.combined else prepare,
            device_constants=args.combined,
        )
    finally:
        rt.close()
