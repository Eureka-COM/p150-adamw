"""Continue a saved update, pin the previous record against the historical trajectory."""

import argparse
from pathlib import Path

import torch

from linked_memory import combine, validate
from live_batch import (
    CoreGradient,
    LayerTensors,
    capture,
    digest,
    factory_for,
    front,
    open_device,
    read_state,
    save,
    stack_study,
)
from live_reverse import backward, source
from live_update import match
from live_update import run as update
from updated_core import run as memory


def resume(previous, n):
    if n == 1 and previous is None:
        layers, _, _ = stack_study.build(None)
        w = torch.cat([p.detach().flatten() for p in layers[0].parameters()])
        if w.numel() != 199976 or not torch.isfinite(w).all():
            raise ValueError("initial weights")
        w = torch.nn.functional.pad(w, (0, 728))
        print("INITIAL", digest(w), flush=True)
        return [w, torch.zeros_like(w), torch.zeros_like(w)]
    if not 2 <= n <= 100 or previous is None:
        raise ValueError("step range")
    record = source(previous)
    states = {k: record[k] for k in ("w", "m", "v")}
    match(n - 1, record["loss"], record["g"], states)
    return read_state(previous, digest(*states.values()))


def run(
    rt,
    n,
    previous,
    folder,
    *,
    device_root=None,
    device_power=None,
    device_shift=False,
    device_mask=False,
    device_projection=False,
    device_dcore=False,
    device_layer=False,
    device_grad=False,
    carry=None,
    device_weights=False,
    device_constants=False,
):
    if device_layer and not device_dcore:
        raise ValueError("layer transfers require dcore")
    transfers = LayerTensors(rt, n) if device_layer else None
    if device_grad:
        if not device_layer or device_root is None:
            raise ValueError("device gradients require layer and root")
        from gradient_pack import Gradients

        transfers.gradients = Gradients(rt, n)
    if device_dcore and not device_projection:
        raise ValueError("device dcore requires device projection")
    if device_projection and not (device_mask and device_shift):
        raise ValueError("device projection needs mask and shift")
    if device_mask and device_power is None:
        raise ValueError("device mask needs power")
    state = resume(previous, n)
    make = factory_for(state[0])
    print("BEGIN LINKED", n, flush=True)
    weights = None
    if device_weights:
        if not device_grad or carry is None:
            raise ValueError("weight views need device state and gradients")
        from weight_views import Weights

        origin, source_weight = carry.for_forward(rt, n, state[0])
        weights = Weights(rt, n, source_weight, state[0], origin)
        transfers.weights = weights
    cache = {}
    factors = None
    if device_power is not None:
        from device_heads import for_model

        layers, ctx, _ = make(None)
        factors = for_model(
            rt, device_power, layers[0], ctx, device_mask=device_mask, weights=weights
        )
        print("POWER FORWARD", n, flush=True)
    shifts = {} if device_shift else None
    core_cache = {} if device_projection else None
    cores, window = memory(
        rt,
        make,
        n,
        cache=cache,
        retain_scan=True,
        factors=factors,
        shifts=shifts,
        core_cache=core_cache,
        transfers=transfers,
    )
    resident = combine(rt, cache)
    # Retain the original device tensor rather than the reconstructed pair.
    resident["state"] = window.state
    fields = validate(rt, resident, capture(n, factory=make), "produce")
    save(folder / "forward.safetensors", dict(cores=cores, **fields))
    front_values = resident if factors is None else dict(resident, gain=factors.gain)
    if core_cache is not None:
        front_values = dict(front_values, cores=core_cache["cores"])
    core_gradient = CoreGradient(rt, n) if device_dcore else None
    first = front(
        rt,
        n,
        make,
        cores=cores,
        resident=front_values,
        core_gradient=core_gradient,
        transfers=transfers,
    )
    save(folder / "front.safetensors", first)
    backward(
        rt,
        n,
        make,
        first,
        folder,
        resident=resident,
        window=window,
        factors=factors,
        shifts=shifts,
        core_gradient=core_gradient,
        transfers=transfers,
    )
    if core_gradient is not None and not core_gradient.used:
        raise ValueError("dcore did not reach the gate")
    update(
        rt,
        n,
        state,
        first,
        source(folder / "back.safetensors"),
        folder,
        device_loss=True,
        device_root=device_root,
        carry=carry,
        device_constants=device_constants,
        transfers=transfers,
    )
    if transfers is not None:
        transfers.finish()
    if weights is not None:
        weights.finish()
    if getattr(rt, "g3_fill", None) is not None:
        rt.g3_fill.finish()
    print("DONE LINKED", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("n", type=int)
    args = ap.parse_args()
    rt = open_device()
    try:
        run(rt, args.n, args.previous, args.folder)
    finally:
        rt.close()
