"""Isolate both G3 norms and FFN pointwise gradients on a pinned CPU trajectory."""

import argparse
from pathlib import Path

import torch

from g3_two_cpu import cases
from live_batch import capture, digest, factory_for, open_device, save
from live_update import match
from step_from_tt import words

# isort: split
from ffn_backward import deriv
from ffn_cases import capture as ffn
from norm_default import compute
from sleef_silu import activation, validate


def inputs(i, make):
    t = capture(i, factory=make)
    f = ffn(i, factory=make)

    def features(x):
        return x.reshape(1, 1, 64, -1)

    def vector(x):
        return x.reshape(1, 1, 1, 128)

    return {
        "x": torch.cat([t["x"], features(f["residual"])], 1),
        "w": torch.cat([t["norm"], vector(f["norm"])], 1),
        "dy": torch.cat([t["dh"], features(f["dz"])], 1),
        "skip": torch.cat([features(f["dresidual"]), features(f["dy"])], 1),
        "y": torch.cat([t["h"], features(f["z"])], 1),
        "dx": torch.cat([t["dx"], features(f["dresidual"])], 1),
        "dw": torch.cat([t["dnorm"], vector(f["dnorm"])], 1),
        **{name: features(f[name]) for name in ("gate", "up", "dact", "dgate", "dup")},
    }


def group(rt, rows, begin):
    t = {k: torch.cat([row[k] for row in rows], 1).contiguous() for k in rows[0]}
    print(
        "INPUT",
        begin,
        len(rows),
        digest(*[t[k] for k in ("x", "w", "dy", "skip", "gate", "up", "dact")]),
        flush=True,
    )

    def put(k):
        return rt.rep(t[k])

    out = compute(rt, put("x"), put("w"), put("dy"), skip=put("skip"))
    validate(t["gate"], wide=True)
    z = put("gate")
    s, sig = activation(rt, z, wide=True, refine=True)
    da = put("dact")
    out["dup"] = da * s
    out["dgate"] = deriv(rt, z, put("up"), da, sig)
    faults = {}
    for key, v in out.items():
        result = rt.chips(v).contiguous()
        eq, first = words(result, t[key])
        print("VJP", begin, key, int(eq.sum()), eq.numel(), first, flush=True)
        if not eq.all():
            faults[key] = result.clone()
            faults["ref_" + key] = t[key]
            for j, part in enumerate(eq.reshape(len(rows), -1)):
                if not part.all():
                    print("FAILURE", begin + j, key, int((~part).sum()), flush=True)
    return faults


def run(rt, folder):
    rows = []
    failure = 0
    for i, w, _, _, g, _, after, loss in cases(100, with_loss=True):
        match(i, loss, g, after)
        rows.append(inputs(i, factory_for(w)))
        if len(rows) == 10:
            diffs = group(rt, rows, i - 9)
            if diffs:
                save(folder / f"group{i}.safetensors", diffs)
                failure += 1
            rows.clear()
    if failure:
        raise ValueError(f"failed groups {failure}")
    print("DONE VJP 100", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    rt = open_device()
    try:
        run(rt, args.folder)
    finally:
        rt.close()
