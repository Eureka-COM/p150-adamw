"""Isolate three AdamW-to-forward transitions without running full new gradients."""

import sys
from pathlib import Path

import torch

from audit_live import digest, spans
from device_profile import Root
from device_states import DeviceStates
from gradient_pack import SHAPES, Gradients
from linked_step import resume
from live_update import KEYS, match, open_device, stack_study, update
from probe_weights import expected
from replay_packed import fixture
from step_from_tt import require
from weight_views import Weights, verify

# isort: split
from hybrid_block import norm


def run(rt, base):
    root = Root(rt.device)
    layout = [(k, i, j) for k, (i, j) in spans().items()]
    for n in (1, 53, 99):
        print("TRANSITION", n, n + 1, flush=True)
        if n == 1:
            prev = resume(None, 1)
        else:
            start = fixture(base, n - 1)
            prev = [start[k] for k in KEYS]
        carry = DeviceStates(rt, n)
        g = fixture(base, n)["g"]
        inputs = {}
        for name, i, j in layout:
            inputs.setdefault(name.split("_memory.")[-1], []).append(g[i:j])
        pack = Gradients(rt, n)
        for name, parts in inputs.items():
            pack.add(name, rt.rep(torch.cat(parts).reshape(SHAPES[name])))
        result = update(
            rt, n, prev, g, layout, device_root=root, gradients=pack, carry=carry
        )
        record = fixture(base, n)
        match(n, record["loss"], g, result)
        for key in KEYS:
            require("replay." + key, result[key], record[key])
        origin, source = carry.for_forward(rt, n + 1, None)
        if origin != "carry" or source is not carry.buffers[0]:
            raise ValueError("weight origin")
        views = Weights(rt, n + 1, source, result["w"], origin)
        refs = expected(record["w"])
        layers, _, x = stack_study.build(None)
        data, _ = stack_study.batch(x, n + 1)
        layer = layers[0].attention_norm
        with torch.no_grad():
            layer.weight.copy_(refs["attention_norm.weight"].flatten())
            reference = layer(data)
        saved = {}
        for name, t in refs.items():
            value = views.take(rt, name, t)
            saved[name] = rt.chips(value)
            if name == "attention_norm.weight":
                y = norm(rt, rt.rep(data.unsqueeze(1)), None, device_weight=value)
                actual = rt.chips(y).squeeze(1)
                require("next_norm", actual, reference)
                print("NEXT NORM", n + 1, digest(actual), flush=True)
            if (
                name in ("attention_norm.weight", "ffn_norm.weight")
                and views.again(rt, name) is not value
            ):
                raise ValueError("identity")
        views.finish()
        old = expected(prev[0])
        diff = sum(
            int(
                (
                    v.contiguous().view(torch.int32)
                    != old[k].contiguous().view(torch.int32)
                ).sum()
            )
            for k, v in refs.items()
        )
        if diff == 0:
            raise ValueError("unchanged transition")
        try:
            for key, value in saved.items():
                verify(value, old[key])
        except ValueError as e:
            if str(e) != "device weight mismatch":
                raise
        else:
            raise ValueError("accepted stale weight")
        print("REJECT STALE", n + 1, diff, flush=True)
    print("PASS TRANSITIONS 3", flush=True)


if __name__ == "__main__":
    rt = open_device()
    try:
        run(rt, Path(sys.argv[1]))
    finally:
        rt.close()
