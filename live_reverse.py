"""Backpropagate from the verified front gradients at updated G3 weights."""

import argparse
import hashlib
from pathlib import Path

from safetensors.torch import load_file

from live_batch import (
    FIRST,
    capture,
    digest,
    factory_for,
    open_device,
    read_state,
    save,
)

# isort: split
from continue_core import finish
from reverse_projection import Projection

from step_from_tt import require


def source(path):
    print(
        "SOURCE", path.name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True
    )
    return load_file(path)


def backward(
    rt,
    number,
    make,
    front,
    folder,
    *,
    resident=None,
    window=None,
    factors=None,
    shifts=None,
    core_gradient=None,
    transfers=None,
):
    tape = capture(number, factory=make)
    if resident is not None:
        from linked_memory import validate

        validate(rt, resident, tape, "consume")
        for key in resident:
            # Missing device lookups must fail rather than silently upload a CPU value.
            if key != "read":
                del tape[key]
    if window is not None:
        # No projected CPU keys are available to reconstruct the forward scan.
        del tape["kf"]
    if factors is not None:
        if resident is None:
            raise ValueError("forward tensors required")
        for key in ("beta", "gain"):
            require(key, rt.chips(getattr(factors, key)), tape.pop(key))
        if factors.visibility is not None:
            factors.discard_host_conditions(tape)
        resident = dict(resident, beta=factors.beta, gain=factors.gain)
        print("POWER REVERSE", number, flush=True)
    op = Projection(rt, tape, resident=resident)
    op.factors = factors
    op.weight_views = getattr(transfers, "weights", None)
    if shifts is not None:
        from value_shift import join

        values = join(rt, shifts)
        for k, v in zip(
            ("xv", "value_interp", "next", "complement"), values, strict=True
        ):
            ref = 1 - tape["value_interp"] if k == "complement" else tape[k]
            require("shift." + k, rt.chips(v), ref)
        for k in ("xv", "value_interp", "next"):
            del tape[k]
        op.shift_inputs = values
        print("SHIFT CONSUME", number, flush=True)
    dc = front["dcore"]
    require("dcore", dc, tape["dcore"])
    print("DCORE", number, digest(dc), flush=True)
    value = op.put(dc) if core_gradient is None else core_gradient.take(rt, number)
    checked = op.check("dcore", value)
    op.stop()
    dr, gl = op.gate(checked)
    dq, dk, dv = op.read(dr)
    op.stop()
    save(
        folder / "read.safetensors",
        {
            key: rt.chips(value).contiguous()
            for key, value in zip(
                ("dq", "dk", "dv", "dgl"), (dq, dk, dv, gl), strict=True
            )
        },
    )
    normalized = None
    if transfers is not None:
        normalized = transfers.take(rt, number, "h", tape.pop("h"))
    dh = finish(
        rt,
        op,
        dq,
        dk,
        dv,
        gl,
        folder / "back.safetensors",
        window=window,
        normalized=normalized,
        gradients=getattr(transfers, "gradients", None),
    )
    if transfers is not None:
        transfers.store(rt, number, "dh", dh)
    print("DONE LIVE BACK", number, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("front", type=Path)
    args = ap.parse_args()
    w, _, _ = read_state(args.previous, FIRST)
    rt = open_device()
    try:
        backward(rt, 2, factory_for(w), source(args.front), args.folder)
    finally:
        rt.close()
