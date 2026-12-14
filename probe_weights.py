"""Check the 12 device weight tensors against independently constructed operands."""

import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from audit_live import sha
from live_batch import factory_for, open_device
from weight_views import Weights

# isort: split
from projection_bits import pack, weights


def expected(w):
    net = factory_for(w)(None)[0][0]
    params = {k: v.detach() for k, v in net.named_parameters()}

    def both(s):
        return torch.stack(
            [params[name + "_memory." + s] for name in ("short", "long")]
        ).unsqueeze(0)

    out = {
        k: v.view(1, 1, -1, v.size(-1))
        for k, v in params.items()
        if "_memory." not in k
    }
    out["proj_out"] = both("proj_out.weight")
    out["projection"] = pack(weights(net), 1)[0]
    out["reverse"] = torch.cat(
        [both("proj_kf.weight"), F.pad(both("proj_v.weight"), (0, 0, 0, 4))], dim=1
    )
    for k in ("short", "long"):
        out[k + ".interp"] = params[k + "_memory.value_interp"].reshape(1, 4, 1, 1)
    out["exponent"] = both("bandwidth_exponent").reshape(1, 8, 1, 1).expand(1, 8, 64, 1)
    out["coefficients"] = torch.cat(
        [
            both(k).reshape(1, 8, 1, 1)
            for k in ("bandwidth_bias", "bandwidth_scale", "value_scale")
        ],
        3,
    )
    return out


def stress():
    w = torch.arange(200704, dtype=torch.float32) - 100000
    w[199976:] = 0
    w[0] = -0.0
    w[199975] = -0.0
    return w


def probe(rt, i, w):
    views = Weights(rt, i, rt.rep(w.view(1, 1, 448, 448)), w, "seed")
    expected_values = expected(w)
    for name, t in expected_values.items():
        v = views.take(rt, name, t)
        if (
            name in ("attention_norm.weight", "ffn_norm.weight")
            and views.again(rt, name) is not v
        ):
            raise ValueError("identity")
    views.finish()
    print(
        "CHECKED WEIGHTS",
        i,
        len(expected_values),
        sum(t.numel() for t in expected_values.values()),
        flush=True,
    )


if __name__ == "__main__":
    file = Path(sys.argv[1])
    if sha(file) != "18fa9de33261db6f9ebada83d337895189593db68884ff2ebebd6f4e03d2896e":
        raise ValueError("fixture")
    rt = open_device()
    try:
        probe(rt, 1, stress())
        probe(rt, 2, load_file(file)["w"])
    finally:
        rt.close()
