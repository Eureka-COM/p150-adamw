"""Compute memory outputs from updated weights on the simulator, retaining CPU bridges."""

import argparse
from pathlib import Path

import torch

from live_batch import FIRST, digest, factory_for, open_device, read_state, save
from step_from_tt import require, stack_study

# isort: split
from hybrid_block import dot, memory, norm
from projection_bits import pack, refined_mac, unpack, weights


@torch.no_grad()
def run(
    rt,
    make,
    number,
    *,
    device_read=True,
    cache=None,
    retain_scan=False,
    factors=None,
    shifts=None,
    core_cache=None,
    transfers=None,
):
    net, ctx, x = make(None)
    layer = net[0]
    data, _ = stack_study.batch(x, number)
    views = getattr(transfers, "weights", None)
    weight = (
        None
        if views is None
        else views.take(
            rt,
            "attention_norm.weight",
            layer.attention_norm.weight.detach().view(1, 1, 1, 128),
        )
    )
    h = norm(rt, rt.rep(data.unsqueeze(1)), layer.attention_norm, device_weight=weight)
    gold = layer.attention_norm(data)
    observed_h = rt.chips(h)
    require("normalization", observed_h.squeeze(1), gold)
    if transfers is not None:
        transfers.store(rt, number, "h", h)

        print("LAYER NORMALIZED", number, digest(observed_h), flush=True)
    names = weights(layer)
    w, spans = pack(names, 1)
    tt = rt.ttnn.tt
    result = dot(
        rt,
        h,
        rt.rep(w) if views is None else views.take(rt, "projection", w),
        "input.projection",
        mac=lambda a, b, c: refined_mac(tt, a, b, c),
    )
    projected = None
    if core_cache is not None:
        if core_cache or not retain_scan or shifts is None:
            raise ValueError("missing projection route")
        from device_projection import split

        projected = split(rt, result, spans)
        print("PROJECTION SPLIT", number, flush=True)
    parts = unpack(rt.chips(result), spans, 1, names)
    for name, v in parts.items():
        require(name, v.squeeze(1), torch.nn.functional.linear(gold, names[name]))
    cores = []
    memories = list(layer.memories())
    if retain_scan:
        from scan_link import forward

        if (
            rt.tp != 1
            or cache is None
            or [m.scope for m in memories] != ["short", "long"]
        ):
            raise ValueError("one-chip scan layout")
        x = torch.cat([parts[m.scope + ".proj_kf"] for m in memories], dim=1)
        window = forward(rt, x, projected=projected)
        print("WINDOW FORWARD", digest(x), flush=True)
    for index, mem in enumerate(memories):
        kf, vg = (
            parts[mem.scope + "." + suffix].squeeze(1)
            for suffix in ("proj_kf", "proj_v")
        )
        fields = None
        if cache is not None:
            if mem.scope in cache:
                raise ValueError("duplicate scope")
            fields = cache[mem.scope] = {}
        scan_state = (
            tt.slice(
                window.state,
                [0, 4 * index, 0, 0],
                [1, 4 * (index + 1), 64, 32],
                [1] * 4,
            )
            if retain_scan
            else None
        )
        core = memory(
            rt,
            mem,
            ctx,
            kf,
            vg,
            device_read=device_read,
            cache=fields,
            scan_state=scan_state,
            shifts=shifts,
            weights=views,
            visibility=factors.visibility.branch(rt, index)
            if factors is not None and factors.visibility is not None
            else None,
            head_pair=factors.branch(rt, index) if factors is not None else None,
            projected=None if projected is None else projected.branch(rt, index),
        )
        cores.append(core)
    if projected is None:
        combined = torch.cat([rt.chips(v) for v in cores], 1)
    else:
        core_cache["cores"] = tt.concat(cores, dim=1)
        combined = rt.chips(core_cache["cores"]).contiguous()
        print("PROJECTION MERGE", number, flush=True)
    print("UPDATED_CORE", number, digest(combined), flush=True)
    return (combined, window) if retain_scan else combined


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--host-read", action="store_true")
    args = ap.parse_args()
    w, _, _ = read_state(args.previous, FIRST)
    rt = open_device()
    try:
        save(
            args.folder / "cores.safetensors",
            {"cores": run(rt, factory_for(w), 2, device_read=not args.host_read)},
        )
    finally:
        rt.close()
