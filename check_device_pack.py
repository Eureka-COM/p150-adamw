"""Isolated device test with previously saved gradients and a signed-zero stress case."""

import hashlib
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from gradient_pack import SHAPES, Gradients
from live_batch import digest, layout, open_device, stack_study
from step_from_tt import require


def probe(rt, n, spans, g):
    buffers = {}
    for name, i, j in spans:
        key = name.split("_memory.")[-1]
        buffers.setdefault(key, []).append(g[i:j])
    pack = Gradients(rt, n)
    for name, parts in buffers.items():
        pack.add(name, rt.rep(torch.cat(parts).reshape(SHAPES[name])))
    actual = rt.chips(pack.pack(rt, n, spans)).flatten()
    require("packed.g", actual, g)
    print("PACKED", n, digest(actual), flush=True)


if __name__ == "__main__":
    file = Path(sys.argv[1])
    if (
        hashlib.sha256(file.read_bytes()).hexdigest()
        != "d132cc7bda4751af3fb80f8c2270bd00bdea0078e9d481410149f4fb254bc216"
    ):
        raise ValueError("fixture")
    spans = layout(stack_study.build(None)[0][0])
    rt = open_device()
    try:
        probe(rt, 100, spans, load_file(file)["g"])
        values = torch.arange(200704, dtype=torch.float32)
        for _, i, j in spans:
            values[i] = values[j - 1] = -0.0
        values[199976:] = 0.0
        probe(rt, 0, spans, values)
    finally:
        rt.close()
