"""Four disjoint samples per dispatch. No training or inter-rank reduction."""

import os

import torch
from torch.nn import functional as F

from g3_two_cpu import cases
from live_batch import capture, digest, factory_for, stack_study
from live_update import match
from step_from_tt import require

# isort: split
from arm_gate import exp32
from ffn_cases import capture as ffn
from norm_bits import quotient
from ordered_loss import cascade
from read_softmax import softmax
from sleef_silu import activation, validate
from stack_study import ExplicitDot, check_ranks, select


def run(rt, rows):
    def cat(name):
        return torch.cat([r[name] for r in rows]).contiguous()

    def put(x):
        return rt.shard(x.contiguous(), 0)

    mask = rows[0]["mask"]
    if not all(torch.equal(r["mask"], mask) for r in rows):
        raise ValueError("mask")
    s, a, gl = map(cat, ("s", "a", "gl"))
    validate(a, wide=True)
    if not torch.isfinite(gl).all() or gl.abs().max() > 4.5:
        raise ValueError("gate")

    def check(label, value, y):
        x = rt.chips(value)
        if x.shape[0] != 4 or y.shape != x.shape:
            raise ValueError(label)
        for idx, r in enumerate(rows):
            require(f"mesh.{r['n']}.{idx}.{label}", x[idx], y[idx])
        print("OUTPUT", label, digest(x), flush=True)

    print(
        "INPUT",
        *(r["n"] for r in rows),
        digest(s, a, gl, mask, cat("out"), cat("teacher")),
        flush=True,
    )
    check("prob", softmax(rt, put(s), mask), cat("p"))
    tt = rt.ttnn.tt
    den = exp32(rt, tt.neg(put(gl))) + 1.0
    check("gate", quotient(tt, rt.rep(torch.ones_like(gl[:1])), den), cat("rg"))
    y, z = activation(rt, put(a), wide=True, refine=True)
    check("silu", y, F.silu(a))
    check("sigmoid", z, a.sigmoid())
    check("loss", cascade(rt, put(cat("out")), put(cat("teacher")), 8), cat("loss"))


def main():
    target, mesh, ranks, _ = select(os.environ["TT_METAL_SIMULATOR"])
    if os.getenv("CUDA_VISIBLE_DEVICES") != "" or ranks != 4:
        raise ValueError("expected 4 simulated chips")
    rt = ExplicitDot.open(mesh, dtype="float32")
    try:
        print("TARGET", target, check_ranks(rt, 4), flush=True)
        rows = []
        for n, w, _, _, g, _, after, loss in cases(100, with_loss=True):
            match(n, loss, g, after)
            if n not in (1, 2, 3, 5, 63, 96, 99, 100):
                continue
            make = factory_for(w)
            t = capture(n, factory=make)
            layers, ctx, x = make(None)
            batch, teacher = stack_study.batch(x, n)
            out = layers[0](batch, ctx).detach()
            r = {k: t[k] for k in ("s", "p", "mask", "rg")}
            r.update(
                n=n,
                a=ffn(n, factory=make)["gate"].unsqueeze(1),
                gl=t["vg"][..., 128:].transpose(2, 3).reshape(1, 8, 64, 1),
                out=out.unsqueeze(1),
                teacher=teacher.unsqueeze(1),
                loss=loss.reshape(1, 1, 1, 1),
            )
            rows.append(r)
            if len(rows) == 4:
                run(rt, rows)
                rows.clear()
        print("DONE MESH", target, flush=True)
    finally:
        rt.close()


if __name__ == "__main__":
    main()
