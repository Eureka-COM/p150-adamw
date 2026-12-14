"""Replay archived gradients, isolating TT packing and the recurrent AdamW state."""

import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_live import digest, sha, spans
from device_profile import Root
from device_states import DeviceStates
from gradient_pack import SHAPES, Gradients
from linked_step import resume
from live_update import KEYS, match, open_device, update
from step_from_tt import require


def fixture(base, n):
    if n < 3:
        folder = "g328-grid-171647"
        sig = (
            "18fa9de33261db6f9ebada83d337895189593db68884ff2ebebd6f4e03d2896e",
            "fff88814cabcbad8248fbf1de0cedc6f22db9631c6f10c16a82a5e6123cc423a",
        )[n - 1]
    else:
        folder = "g323-cpu-152810"
        table = Path(__file__).resolve().parents[1] / "p150-distributed/cpu23.tsv"
        number, _, sig = table.read_text().splitlines()[n - 3].split()
        if int(number) != n:
            raise ValueError("fixture order")
    f = base / folder / f"step{n}" / "result.safetensors"
    if sha(f) != sig:
        raise ValueError("fixture")
    print("FIXTURE", n, sig, flush=True)
    return load_file(f)


def run(rt, base, *, prepare=None, device_constants=False):
    prev = resume(None, 1)
    carry = DeviceStates(rt, 1)
    root = Root(rt.device)
    layout = [(k, i, j) for k, (i, j) in spans().items()]
    for n in range(1, 101):
        if prepare is not None:
            prepare(rt, carry, n, prev[0])
        data = fixture(base, n)
        g = data["g"]
        buffers = {}
        for name, i, j in layout:
            buffers.setdefault(name.split("_memory.")[-1], []).append(g[i:j])
        pack = Gradients(rt, n)
        for name, parts in buffers.items():
            pack.add(name, rt.rep(torch.cat(parts).reshape(SHAPES[name])))
        result = update(
            rt,
            n,
            prev,
            g,
            layout,
            device_root=root,
            gradients=pack,
            carry=carry,
            device_constants=device_constants,
        )
        for k in KEYS:
            require("replay." + k, result[k], data[k])
        match(n, data["loss"], g, result)
        prev = [result[k] for k in KEYS]
        print("REPLAY STATE", n, digest(*prev), flush=True)
    print(
        "PASS PACK REPLAY 100" if prepare is None else "PASS VIEW REPLAY 100",
        flush=True,
    )


if __name__ == "__main__":
    rt = open_device()
    try:
        if sys.argv[2:] not in ([], ["--device-constants"]):
            raise ValueError("unexpected replay arguments")
        run(rt, Path(sys.argv[1]), device_constants=len(sys.argv) == 3)
    finally:
        rt.close()
