"""Consecutive updates on a simulator. The independent CPU model starts with the original fixture."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from live_batch import (
    FIRST,
    PADDED,
    N,
    digest,
    factory_for,
    open_device,
    read_state,
    save,
    stack_study,
)
from live_reverse import source
from step_from_tt import (
    _flatten,
    bridge_root,
    compare,
    compute,
    require,
    unpack_gradients,
)

# isort: split
from norm_bits import quotient
from projection_bits import compensated_mac, refined_mac

KEYS = ("w", "m", "v")


def reference(n):
    layers, ctx, x = stack_study.build(None)
    model = layers[0]
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=5e-4,
        betas=(0.9, 0.99),
        eps=1e-6,
        weight_decay=0.01,
        foreach=False,
        fused=False,
    )

    def pack(key):
        key = {"m": "exp_avg", "v": "exp_avg_sq"}.get(key, key)
        parts = [
            (p.detach() if key == "w" else opt.state[p][key]).flatten()
            for p in model.parameters()
        ]
        return F.pad(torch.cat(parts), (0, PADDED - N))

    if not 1 <= n <= 100:
        raise ValueError("step")
    for i in range(1, n + 1):
        opt.zero_grad(set_to_none=True)
        x0, target = stack_study.batch(x, i)
        data = x0.detach().requires_grad_()
        out = model(data, ctx)
        loss = F.mse_loss(out, target)
        loss.backward()
        if i == n:
            if n == 1:
                w = pack("w")
                prev = [w, torch.zeros_like(w), torch.zeros_like(w)]
            else:
                prev = [pack(key) for key in KEYS]
            _, grad, spans = _flatten(model)
        opt.step()
        if any(opt.state[p]["step"].item() != i for p in model.parameters()):
            raise ValueError("step number")
    return (
        prev,
        grad,
        spans,
        out.detach(),
        data.grad,
        loss.detach(),
        {k: pack(k) for k in KEYS},
    )


def assembled(rt, n, make, front, back, *, device_loss=False, transfers=None):
    layers, _, x = make(None)
    model = layers[0]
    data, target = stack_study.batch(x, n)
    observed = unpack_gradients(model, front, back)

    def take(key, host):
        if transfers is None:
            return rt.rep(host)
        return transfers.take(rt, n, key, host)

    views = getattr(transfers, "weights", None)
    norm = compute(
        rt,
        rt.rep(data.unsqueeze(1)),
        rt.rep(model.attention_norm.weight.detach().reshape(1, 1, 1, 128))
        if views is None
        else views.again(rt, "attention_norm.weight"),
        take("dh", back["dh"]),
        skip=take("skip", front["skip"]),
    )
    if getattr(transfers, "gradients", None) is not None:
        transfers.gradients.add("attention_norm.weight", norm["dw"])
    observed["attention_norm.weight"] = rt.chips(norm["dw"]).reshape(128)
    for name, p in model.named_parameters():
        p.grad = observed[name]
    weights, grad, spans = _flatten(model)
    out = front["output"].squeeze(1)
    dx = rt.chips(norm["dx"]).squeeze(1)
    if device_loss:
        from ordered_loss import cascade

        loss = rt.chips(
            cascade(rt, take("output", front["output"]), rt.rep(target.unsqueeze(1)), 8)
        ).reshape(())
        print("DEVICE LOSS", n, flush=True)
    else:
        loss = F.mse_loss(out, target)
    return weights, grad, spans, out, dx, loss


def update(
    rt,
    n,
    prev,
    grad,
    spans,
    *,
    device_root=None,
    gradients=None,
    carry=None,
    device_constants=False,
):
    tt = rt.ttnn.tt

    def put(x):
        return rt.rep(x.expand(PADDED).contiguous().reshape(1, 1, 448, 448))

    def get(x):
        return rt.chips(x).flatten().clone()

    def const(x):
        return put(torch.tensor(x, dtype=torch.float32))

    if device_constants and device_root is None:
        raise ValueError("device constants require device root")
    if carry is None:
        mode = "upload"
        w, m, v = [put(x) for x in prev]
    else:
        if device_root is None or gradients is None:
            raise ValueError("state carry requires device gradients and root")
        mode, (w, m, v) = carry.acquire(rt, n, prev, put)
    for key, t, x in zip(KEYS, (w, m, v), prev, strict=True):
        require(mode + "." + key, get(t), x)
    if carry is not None:
        print("ADAM INPUT", n, mode, digest(*prev), flush=True)
    if gradients is None:
        g = put(grad)
        require("upload.g", get(g), grad)
    else:
        g = gradients.pack(rt, n, spans)
        packed = get(g)
        require("packed.g", packed, grad)
        print("GRAD PACK", n, 13, 21, N, PADDED, digest(packed), flush=True)
    if device_root is not None:
        roots = []

        def apply(t):
            r = device_root(t)
            roots.append(r)
            return r

        if device_constants:
            from device_constants import DeviceConstants

            const = DeviceConstants(w, n)
        weight, next_m, next_v = update_tensors(tt, n, w, m, v, g, const, apply)
        if device_constants:
            const.finish()
        values = {"w": get(weight), "m": get(next_m), "v": get(next_v)}
        # Reference readback only after the weight has already been computed.
        require("profile.sqrt", get(roots[0]), bridge_root(values["v"], spans))
        if carry is not None:
            carry.store(rt, n, (weight, next_m, next_v))
            print("ADAM OUTPUT", n, digest(*(values[k] for k in KEYS)), flush=True)
        print("DEVICE ROOT", n, flush=True)
        return values
    v_cpu = None

    def sqrt(x):
        nonlocal v_cpu
        v_cpu = get(x)
        return put(bridge_root(v_cpu, spans))

    weight, next_m, _ = update_tensors(tt, n, w, m, v, g, const, sqrt)
    return {"w": get(weight), "m": get(next_m), "v": v_cpu}


def update_tensors(tt, n, w, m, v, g, const, sqrt):
    """Use the same operation order for flat and row-sharded FP32 AdamW."""
    next_m = compensated_mac(const(1 - 0.9), g - m, m)
    next_v = refined_mac(tt, g * (1 - 0.99), g, v * 0.99)
    den = quotient(tt, sqrt(next_v), const((1 - 0.99**n) ** 0.5)) + 1e-6
    weight = w * (1 - 0.0005 * 0.01) + quotient(
        tt, next_m * (-0.0005 / (1 - 0.9**n)), den
    )
    return weight, next_m, next_v


def match(n, loss, g, after):
    sig = digest(loss, g, *(after[k] for k in KEYS))
    line = f"MATCH {n} {loss.view(torch.int32).item():08x} {N} {sig}"
    log = Path(__file__).with_name("series16.log").read_text().splitlines()
    rows = [row for row in log if row.startswith("MATCH ")]
    if (
        len(rows) != 150
        or rows[50:100] != rows[100:]
        or not 1 <= n <= 100
        or rows[n - 1] != line
    ):
        raise ValueError(line)
    print(line, flush=True)


def run(
    rt,
    n,
    prev,
    front,
    back,
    folder,
    *,
    device_loss=False,
    device_root=None,
    transfers=None,
    carry=None,
    device_constants=False,
):
    make = factory_for(prev[0])
    w, g, spans, out, dx, loss = assembled(
        rt, n, make, front, back, device_loss=device_loss, transfers=transfers
    )
    require("installed", w, prev[0])
    actual = update(
        rt,
        n,
        prev,
        g,
        spans,
        device_root=device_root,
        gradients=getattr(transfers, "gradients", None),
        carry=carry,
        device_constants=device_constants,
    )
    # Do not construct the independent reference until the TT update has returned.
    pre, ref_g, ref_spans, ref_out, ref_dx, ref_loss, ref_states = reference(n)
    if spans != ref_spans:
        raise ValueError("layout")
    for key, t, r in zip(KEYS, prev, pre, strict=True):
        require("previous." + key, t, r)
    require("output", out, ref_out)
    require("dx", dx, ref_dx)
    require("loss", loss, ref_loss)
    for name, i, j in spans:
        require(name, g[i:j], ref_g[i:j])
    if not compare(f"live{n}", actual, ref_states, spans):
        raise ValueError("update")
    for t in (*actual.values(), g):
        if t[N:].view(torch.int32).any():
            raise ValueError("padding")
    match(n, loss, g, actual)
    print("STATE", n, digest(*(actual[k] for k in KEYS)))
    print("GRADIENT", n, N, digest(g[:N]))
    record = {**actual, "g": g, "dx": dx, "out": out, "loss": loss}
    expected = {
        **ref_states,
        "g": ref_g,
        "dx": ref_dx,
        "out": ref_out,
        "loss": ref_loss,
    }
    save(
        folder / "result.safetensors",
        {**record, **{"cpu_" + k: v.contiguous() for k, v in expected.items()}},
    )
    print("DONE LIVE UPDATE", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("front", type=Path)
    ap.add_argument("back", type=Path)
    args = ap.parse_args()
    state = read_state(args.previous, FIRST)
    rt = open_device()
    try:
        run(rt, 2, state, source(args.front), source(args.back), args.folder)
    finally:
        rt.close()
