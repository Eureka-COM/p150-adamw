"""Isolated AdamW test. Each worker reads only the common synthetic inputs."""

import argparse
import math
import os
import struct
import time
from pathlib import Path
from types import SimpleNamespace

from block65 import PARAMS
from snapshot67 import SIZE, require, sha

SIM = "e743906db23c1f94006aa4b1609117d268e07d576880f93e5b920cebedd6cee3"
STEPS = ("cold", "pulse", "decay1", "decay2")


def inputs():
    def repeat(values):
        page = struct.pack("<256f", *values)
        return (page * (SIZE // len(page) + 1))[:SIZE]

    weights = repeat((1 if i % 2 else -1) * (64 + i) / 256 for i in range(256))
    pulse = repeat(
        (1 if i % 4 < 2 else -1) * (17 + i % 29) * 2.0 ** (-7 - i % 16)
        for i in range(256)
    )
    zero = bytes(SIZE)
    return weights, (zero, pulse, zero, zero)


def arrays(raw):
    import torch

    v = torch.frombuffer(bytearray(raw), dtype=torch.float32)
    offset = 0
    result = {}
    for k, (_, _, shape) in PARAMS.items():
        end = offset + math.prod(shape)
        result[k] = v[offset:end].view(shape)
        offset = end
    require(offset == v.numel() == 199976, "input size")
    return result


def save(folder, n, state):
    import torch

    blob = bytearray()
    require(len(state) == 3, "banks")
    for bank in state:
        require(tuple(bank) == tuple(PARAMS), "keys")
        for k, (_, _, shape) in PARAMS.items():
            a = bank[k].detach().cpu().contiguous()
            require(
                tuple(a.shape) == shape
                and a.dtype == torch.float32
                and torch.isfinite(a).all(),
                k,
            )
            blob.extend(a.numpy().tobytes())
    require(len(blob) == 3 * SIZE, "output size")
    with (folder / f"{n}.bin").open("xb") as f:
        f.write(blob)
    print("STATE", n, STEPS[n - 1], sha(blob), flush=True)


def cuda(folder, w, grads):
    from reference_worker import idle

    print("IDLE", idle())
    import torch
    from g3_capture import OPT

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "visibility")
    torch.cuda.set_per_process_memory_fraction(0.40)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 5090", "GPU")
    require(
        OPT
        == {
            "lr": 5e-4,
            "betas": (0.9, 0.99),
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "fused": False,
        },
        "settings",
    )
    print(
        "CUDA",
        torch.__version__,
        torch.version.cuda,
        torch.cuda.get_device_name(0),
        OPT,
    )
    params = {k: torch.nn.Parameter(x.cuda()) for k, x in arrays(w).items()}
    opt = torch.optim.AdamW(params.values(), **OPT)
    for n, raw in enumerate(grads, 1):
        for k, g in arrays(raw).items():
            params[k].grad = g.cuda()
        opt.step()
        torch.cuda.synchronize()
        require(all(opt.state[p]["step"].item() == n for p in params.values()), "step")
        state = [params] + [
            {k: opt.state[p][tag] for k, p in params.items()}
            for tag in ("exp_avg", "exp_avg_sq")
        ]
        save(folder, n, state)
        time.sleep(0.12)


def simulate(folder, w, grads):
    import tiled66
    from device85 import validate
    from pages85 import PIN

    validate("record", os.environ)
    require(sha(tiled66.source().encode()) == PIN, "writer")
    import ttnn as tt

    sim = Path(os.environ["TT_METAL_SIMULATOR"]).resolve()
    require(sha(sim.read_bytes()) == SIM, "simulator")
    device = tt.open_device(device_id=0)
    try:
        require(str(sim) in Path("/proc/self/maps").read_text(), "mapping")
        print("MAPPED", os.getpid(), sim.name, SIM, PIN)
        rt = SimpleNamespace(device=device, tp=1, ttnn=SimpleNamespace(tt=tt))

        def upload(raw):
            return {
                k: tt.from_torch(
                    a,
                    dtype=tt.float32,
                    layout=tt.TILE_LAYOUT,
                    device=device,
                    memory_config=tt.DRAM_MEMORY_CONFIG,
                )
                for k, a in arrays(raw).items()
            }

        state = upload(w), upload(bytes(SIZE)), upload(bytes(SIZE))
        for n, raw in enumerate(grads, 1):
            print("LAUNCH", n, sha(raw), flush=True)
            state = tiled66.launch(rt, n, PARAMS, state, upload(raw))
            save(
                folder,
                n,
                [{k: tt.to_torch(a) for k, a in bank.items()} for bank in state],
            )
    finally:
        tt.close_device(device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["cuda", "simulate"])
    mode = p.parse_args().mode
    folder = Path(mode)
    folder.mkdir()
    w, grads = inputs()
    print("INPUT", sha(w), *(sha(g) for g in grads))
    (cuda if mode == "cuda" else simulate)(folder, w, grads)
    print("DONE", mode)
