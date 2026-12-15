"""Batch isolated optimizer cases on one GPU or one simulated Blackhole chip."""

import argparse
import math
import os
import struct
import time
from pathlib import Path

from snapshot67 import require, sha

from zero102 import SIM

BASE = (5e-4, 0.9, 0.99, 1e-6, 0.01)
ALT = {
    "lr": (0.002, *BASE[1:]),
    "beta": (BASE[0], 0.75, 0.999, *BASE[3:]),
    "eps": (*BASE[:3], 1e-8, BASE[4]),
    "wd": (*BASE[:4], 0.0),
}
KEYS = (
    "negzero",
    "none",
    "tiny",
    "large",
    "overflow",
    "nan",
    "infinity",
    "cancel",
    "sparse",
    *ALT,
)
STEPS = 100
SPLIT = 50


def options(key):
    lr, b1, b2, eps, wd = ALT.get(key, BASE)
    return {
        "lr": lr,
        "betas": (b1, b2),
        "eps": eps,
        "weight_decay": wd,
        "foreach": False,
        "fused": False,
    }


def constants(key, n):
    lr, b1, b2, eps, wd = ALT.get(key, BASE)
    values = (
        1 - b1,
        1 - b2,
        b2,
        1 / math.sqrt(1 - b2**n),
        eps,
        1 - lr * wd,
        -lr / (1 - b1**n),
    )
    return struct.unpack("<7I", struct.pack("<7f", *values))


def words(key):
    return 16384 if key == "sparse" else 1024


def pattern(key, values, fmt="f"):
    data = struct.pack(f"<{len(values)}{fmt}", *values)
    return (data * (4 * words(key) // len(data) + 1))[: 4 * words(key)]


def initial(key):
    return pattern(key, [(i + 31) / 128 * (-1) ** i for i in range(64)])


def gradient(key, n):
    if key == "none" and n in (1, 3):
        return None
    if key == "negzero" and n != 2:
        return pattern(key, [0x80000000], "I")
    if key == "sparse":
        data = bytearray(4 * words(key))
        struct.pack_into(
            "<f", data, 4 * (0, 1023, 1024, 16383)[n - 1], (-1) ** n * 0.125
        )
        return bytes(data)
    if key == "cancel":
        # A nearly cancelling second pulse for the first moment.
        return pattern(
            key,
            [
                (1.0, -0.9, 1.0, -0.9)[n - 1] * (-1) ** i * 2.0 ** (-i // 2)
                for i in range(16)
            ],
        )
    if key == "tiny":
        return pattern(
            key,
            [
                s | x
                for x in (1, 2, 0x7FFFFF, 0x800000, 0x800001, 0x1F800000)
                for s in (0, 0x80000000)
            ],
            "I",
        )
    if key == "large":
        return pattern(
            key, [s * x for x in (2.0**48, 2.0**60, 2.0**63) for s in (1, -1)]
        )
    if n == 2 and key in ("nan", "infinity", "overflow"):
        vals = {
            "nan": [0x7FC00000, 0x7FC01234],
            "infinity": [0x7F800000, 0xFF800000],
            "overflow": [0x7F7FFFFF, 0xFF7FFFFF, 0x5F800000],
        }[key]
        return pattern(key, [*vals, 0x3E000000], "I")
    return pattern(
        key,
        [
            (-1) ** (n + i) * (1 + (i * 17 + n * 13) % 53) * 2.0 ** (-8 - (i + n) % 9)
            for i in range(128)
        ],
    )


def tensor(data):
    import torch

    return torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(1, 1, -1, 32)


def record(file, n, keys, steps, states):
    for key in keys:
        data = b"".join(
            x.detach().cpu().contiguous().numpy().tobytes() for x in states[key]
        )
        require(len(data) == 12 * words(key), key)
        file.write(data)
        print("ROW", n, key, steps[key], sha(data), flush=True)


def cuda(folder):
    from reference_worker import idle

    print("IDLE", idle())
    import torch
    from g3_capture import OPT

    require(
        options("long") == OPT and os.environ["CUDA_VISIBLE_DEVICES"] == "0", "settings"
    )
    torch.cuda.set_per_process_memory_fraction(0.40)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 5090", "device")
    print("CUDA", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
    for run, keys, count in [("edge", KEYS, 4), ("chain", ("long",), STEPS)]:
        params = {k: torch.nn.Parameter(tensor(initial(k)).cuda()) for k in keys}
        opt = torch.optim.AdamW(
            [{"params": [v], **options(k)} for k, v in params.items()], **OPT
        )
        with (folder / (run + ".bin")).open("xb") as out:
            for n in range(1, count + 1):
                for k, p in params.items():
                    raw = gradient(k, n)
                    p.grad = tensor(raw).cuda() if raw is not None else None
                opt.step()
                torch.cuda.synchronize()
                state = {}
                steps = {}
                for k, p in params.items():
                    a = opt.state.get(p)
                    steps[k] = int(a["step"].item()) if a else 0
                    state[k] = (
                        (p, a["exp_avg"], a["exp_avg_sq"])
                        if a
                        else (p, torch.zeros_like(p), torch.zeros_like(p))
                    )
                record(out, n, keys, steps, state)
                time.sleep(0.025)


def launch(tt, device, buf, cores, state, steps, grads, writer):

    active = [k for k in grads if grads[k] is not None]
    output = dict(state)
    args = tt.RuntimeArgs()
    used = 0
    tensors = []
    for k in active:
        before = (*state[k], grads[k])
        output[k] = tuple(tt.empty_like(a) for a in state[k])
        group = (*before, *output[k])
        tensors.extend(group)
        steps[k] += 1
        addresses = [t.buffer_address() for t in group]
        require(
            all(
                list(tt.TensorAccessorArgs(t).get_compile_time_args()) == [2, 4096]
                for t in group
            ),
            "page",
        )
        for tile in range(words(k) // 1024):
            args[used % 8][used // 8] = [
                *addresses,
                buf.buffer_address(),
                tile,
                tile + 1,
                words(k) // 32,
                32,
                *constants(k, steps[k]),
            ]
            used += 1
    require(
        used == len(cores)
        and len({t.buffer_address() for t in tensors}) == len(tensors),
        "workers",
    )
    ranges = tt.CoreRangeSet([tt.CoreRange(c, c) for c in cores])
    kd = tt.KernelDescriptor(
        kernel_source=writer,
        source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=ranges,
        compile_time_args=[2, 4096],
        runtime_args=args,
        config=tt.WriterConfigDescriptor(),
    )
    tt.generic_op([*tensors, buf], tt.ProgramDescriptor(kernels=[kd]))
    return output


def simulate(folder, extended=False):
    import tiled66
    from device85 import validate
    from pages85 import PIN

    validate("record", os.environ)
    import ttnn as tt

    require(sha(tiled66.source().encode()) == PIN, "kernel")
    if extended:
        import special103

        writer = special103.source()
    else:
        writer = tiled66.source()
    sim = Path(os.environ["TT_METAL_SIMULATOR"]).resolve()
    require(sha(sim.read_bytes()) == SIM, "simulator")
    device = tt.open_device(device_id=0)
    try:
        require(str(sim) in Path("/proc/self/maps").read_text(), "mapping")
        print("MAPPED", os.getpid(), sim.name, SIM, sha(writer.encode()))

        def upload(raw):
            return tt.from_torch(
                tensor(raw),
                dtype=tt.float32,
                layout=tt.TILE_LAYOUT,
                device=device,
                memory_config=tt.DRAM_MEMORY_CONFIG,
            )

        full = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(7, 7))])
        cfg = tt.MemoryConfig(
            tt.TensorMemoryLayout.HEIGHT_SHARDED,
            tt.BufferType.L1,
            tt.ShardSpec(full, (256, 16), tt.ShardOrientation.ROW_MAJOR),
        )
        buf = tt.empty(
            [64 * 256, 16],
            dtype=tt.uint32,
            layout=tt.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=cfg,
        )
        for run, keys, start, end in [
            ("edge", KEYS, 0, 4),
            ("chain", ("long",), 0, STEPS),
            ("resume", ("long",), SPLIT, STEPS),
        ]:
            steps = dict.fromkeys(keys, start)
            if start:
                snap = (folder / "step50.bin").read_bytes()
                require(
                    len(snap) == 12292 and struct.unpack_from("<I", snap)[0] == SPLIT,
                    "restart",
                )
                state = {
                    "long": tuple(
                        upload(snap[i : i + 4096]) for i in range(4, len(snap), 4096)
                    )
                }
                print("RELOAD", sha(snap))
            else:
                state = {
                    k: (
                        upload(initial(k)),
                        upload(bytes(4 * words(k))),
                        upload(bytes(4 * words(k))),
                    )
                    for k in keys
                }
            with (folder / (run + ".bin")).open("xb") as out:
                for n in range(start + 1, end + 1):
                    values = {k: gradient(k, n) for k in keys}
                    grads = {
                        k: upload(g) if g is not None else None
                        for k, g in values.items()
                    }
                    workers = sum(
                        words(k) // 1024 for k, g in grads.items() if g is not None
                    )
                    cores = [tt.CoreCoord(i % 8, i // 8) for i in range(workers)]
                    state = launch(tt, device, buf, cores, state, steps, grads, writer)
                    cpu = {k: tuple(tt.to_torch(t) for t in state[k]) for k in keys}
                    record(out, n, keys, steps, cpu)
                    if run == "chain" and n == SPLIT:
                        snap = struct.pack("<I", n) + b"".join(
                            a.contiguous().numpy().tobytes() for a in cpu["long"]
                        )
                        (folder / "step50.bin").write_bytes(snap)
                        print("SAVE", sha(snap))
    finally:
        tt.close_device(device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["simulate", "cuda"])
    p.add_argument("--extended", action="store_true")
    args = p.parse_args()
    mode = args.mode
    folder = Path(mode)
    folder.mkdir()
    for key in (*KEYS, "long"):
        print(
            "FIX",
            key,
            sha(initial(key)),
            sha(
                b"".join(
                    gradient(key, i) or b"NONE"
                    for i in range(1, (STEPS if key == "long" else 4) + 1)
                )
            ),
        )
    if mode == "simulate":
        simulate(folder, args.extended)
    else:
        require(not args.extended, "TT only")
        cuda(folder)
    print("DONE", mode)
