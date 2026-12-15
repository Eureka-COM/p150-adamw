"""Record the logical TT states on the single-chip simulator, or validate upload on mock."""

import argparse
import math
import os
from pathlib import Path

from block65 import PARAMS
from snapshot67 import require, sha

import pages85 as spec
import tiled66


def validate(mode, env):
    require(env.get("CUDA_VISIBLE_DEVICES") == "", "GPU disabled")
    if mode == "mock":
        from mock68 import guard

        guard(env)
    else:
        require(
            mode == "record"
            and env.get("TT_METAL_ARCH_NAME") == "blackhole"
            and env.get("TT_METAL_SIMULATOR", "").endswith("/libttsim_bh.so")
            and env.get("TT_METAL_SLOW_DISPATCH_MODE") == "1"
            and all(
                key not in env
                for key in (
                    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
                    "TT_METAL_NULL_KERNELS",
                    "TT_METAL_EMULE_MODE",
                )
            ),
            "single-chip simulator only",
        )


def selected(count):
    require(type(count) is int and 0 <= count <= 100, "steps")
    return spec.CASES[: 1 + count]


def execute(mode, inputs, isolated, count, dest):
    validate(mode, os.environ)
    require((dest is None) == (mode == "mock"), "output")
    require(sha(tiled66.source().encode()) == spec.PIN, "writer pin")
    data, grad = spec.inputs(inputs, isolated)
    from types import SimpleNamespace

    import torch
    import ttnn as tt

    device = tt.open_device(device_id=0)
    rt = SimpleNamespace(tp=1, device=device, ttnn=SimpleNamespace(tt=tt))

    def upload(raw):
        v = torch.frombuffer(bytearray(raw), dtype=torch.float32)
        bank = {}
        index = 0
        for k, (_, _, shape) in PARAMS.items():
            end = index + math.prod(shape)
            value = v[index:end].view(shape)
            bank[k] = tt.from_torch(
                value,
                dtype=tt.float32,
                layout=tt.TILE_LAYOUT,
                device=device,
                memory_config=tt.DRAM_MEMORY_CONFIG,
            )
            index = end
        require(index == spec.N, "upload")
        return bank

    try:
        if dest is not None:
            dest.mkdir(exist_ok=False)
        for case, n in selected(count):
            if n == 1:
                state = (
                    upload(data[: spec.SIZE]),
                    upload(bytes(spec.SIZE)),
                    upload(bytes(spec.SIZE)),
                )
            raw = (
                grad
                if case == "isolated"
                else data[n * spec.SIZE : (n + 1) * spec.SIZE]
            )
            g = upload(raw)
            state = tiled66.launch(rt, n, PARAMS, state, g)
            if mode == "mock":
                print("MOCK_UPLOAD", case, n, sha(raw), flush=True)
                continue
            record = bytearray()
            for bank in state:
                for k, (_, _, shape) in PARAMS.items():
                    v = tt.to_torch(bank[k]).contiguous()
                    require(
                        tuple(v.shape) == shape
                        and v.dtype == torch.float32
                        and torch.isfinite(v).all(),
                        k,
                    )
                    record.extend(v.numpy().tobytes())
            require(len(record) == 3 * spec.SIZE, "state")
            with (dest / f"{case}-{n}.bin").open("xb") as f:
                f.write(record)
            print("TT_STATE", case, n, sha(raw), sha(record), flush=True)
    finally:
        tt.close_device(device)
    print("DONE", mode, count + 1)


def compare(root, dest, count):
    from audit85 import FIELDS, references

    cases = selected(count)
    require(
        {p.name for p in dest.iterdir()} == {f"{case}-{n}.bin" for case, n in cases},
        "files",
    )
    rows = references(root)
    for case, n in cases:
        role, step, _, ref = next(rows)
        require((case, n) == (role, step), "reference order")
        data = (dest / f"{case}-{n}.bin").read_bytes()
        require(len(data) == 3 * spec.SIZE, "length")
        for i, k in enumerate(FIELDS):
            v = data[i * spec.SIZE : (i + 1) * spec.SIZE]
            if v != ref[k]:
                word = (
                    next(
                        j
                        for j, (a, b) in enumerate(zip(v, ref[k], strict=True))
                        if a != b
                    )
                    // 4
                )
                raise ValueError(f"{case} {n} {k} first difference {word}")
        print("MATCH", case, n, sha(data))
    print("MATCH_WORDS", len(cases) * 3 * spec.N)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("mock", "record", "compare"))
    p.add_argument("path", type=Path)
    p.add_argument("--isolated", type=Path)
    p.add_argument("--dest", type=Path)
    p.add_argument("--steps", type=int, default=2)
    a = p.parse_args()
    selected(a.steps)
    if a.mode == "compare":
        require(a.dest is not None and a.isolated is None, "comparison arguments")
        compare(a.path, a.dest, a.steps)
    else:
        require(a.isolated is not None, "missing gradient")
        execute(a.mode, a.path, a.isolated, a.steps, a.dest)
