"""Use the unchanged 103 optimizer on a new G3 batch and randomized stress cases."""

import argparse
import hashlib
import os
import struct
from pathlib import Path

from snapshot67 import require, sha

import batch103 as batch
import special103
import tiled66

WRITER = "293d36e3004bc9ca4c560ec0dbde09fd80f60c32f35670f0ea529deeaee9a714"


def sequence(seed, key, n):
    data = hashlib.shake_256(f"adamw11/{seed}/{key}/{n}".encode()).digest(
        4 * batch.words(key)
    )
    return struct.unpack(f"<{batch.words(key)}I", data)


def weights(seed, key):
    return b"".join(
        struct.pack("<I", (r & 0x807FFFFF) | ((119 + (r >> 23) % 10) << 23))
        for r in sequence(seed, key, 0)
    )


def sample(seed, key, n):
    if key == "none" and n in (2, 4):
        return None
    if key == "sparse":
        a = bytearray(4 * batch.words(key))
        pos = sequence(seed, key, n)[0] % batch.words(key)
        struct.pack_into("<f", a, 4 * pos, (-1) ** n * (pos + 1) / 16384)
        return bytes(a)
    values = []
    for i, r in enumerate(sequence(seed, key, 1 if key == "cancel" else n)):
        sign = r & 0x80000000
        mant = r & 0x7FFFFF
        if key == "negzero" and n != 1:
            x = 0x80000000 if n == 2 or r & 1 else 0
        elif key == "tiny":
            x = sign | ((r >> 23) % 3 << 23) | max(1, mant)
        elif key == "large":
            x = sign | ((168 + (r >> 23) % 22) << 23) | mant
        elif key in ("nan", "infinity", "overflow") and n == 3 and i % 4:
            x = (
                sign
                | {
                    "nan": 0x7FC00000 | mant,
                    "infinity": 0x7F800000,
                    "overflow": ((192 + (r >> 23) % 63) << 23) | mant,
                }[key]
            )
        elif key == "cancel":
            v = struct.unpack("<f", struct.pack("<I", sign | (122 << 23) | mant))[0]
            x = struct.unpack("<I", struct.pack("<f", v * (1, -0.9, -1, 0.9)[n - 1]))[0]
        else:
            x = sign | ((102 + (r >> 23) % 31) << 23) | mant
        values.append(x)
    return struct.pack(f"<{len(values)}I", *values)


def g3():
    import fresh100

    writer = special103.source()
    require(sha(writer.encode()) == WRITER, "writer")
    import device88
    import stream99
    import whole96

    pin = sha(Path("new.safetensors").read_bytes())
    require(pin != stream99.PIN and device88.tiled66 is tiled66, "fixture")
    old, original = tiled66.source, stream99.PIN
    try:
        stream99.PIN = pin
        tiled66.source = lambda: writer
        print("G3", pin, WRITER, sha(Path(fresh100.__file__).read_bytes()))
        device88.run(
            Path("new.safetensors"),
            1,
            Path("output"),
            whole96,
            varying=True,
            second=True,
        )
    finally:
        tiled66.source, stream99.PIN = old, original


def verify_transfer(key, step, actual, expected):
    if expected is None:
        require(actual is None, "unexpected grad")
        print("TRANSFER", step, key, "NONE")
        return
    import torch

    require(
        actual.dtype == torch.float32
        and tuple(actual.shape) == (1, 1, batch.words(key) // 32, 32),
        "layout",
    )
    data = actual.detach().cpu().contiguous().numpy().tobytes()
    require(data == expected, f"readback {key} {step}")
    print("TRANSFER", step, key, sha(data))


def stress(seed, mode):
    import torch

    from batch103 import KEYS, options, record, tensor

    writer = special103.source()
    require(sha(writer.encode()) == WRITER, "writer")
    directory = Path(mode)
    directory.mkdir()
    for k in KEYS:
        print(
            "CASE",
            k,
            sha(weights(seed, k)),
            *(
                sha(sample(seed, k, n)) if sample(seed, k, n) is not None else "NONE"
                for n in range(1, 5)
            ),
        )
    steps = dict.fromkeys(KEYS, 0)
    with (directory / "edge.bin").open("xb") as out:
        if mode == "cuda":
            from reference_worker import idle

            print("IDLE", idle())
            require(os.environ["CUDA_VISIBLE_DEVICES"] == "0", "visibility")
            torch.cuda.set_per_process_memory_fraction(0.1)
            torch.use_deterministic_algorithms(True)
            require(
                torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 5090", "device"
            )
            print(
                "CUDA",
                torch.__version__,
                torch.version.cuda,
                torch.cuda.get_device_name(0),
            )
            params = {
                k: torch.nn.Parameter(tensor(weights(seed, k)).cuda()) for k in KEYS
            }
            for k, p in params.items():
                verify_transfer(k, 0, p, weights(seed, k))
            opt = torch.optim.AdamW(
                [{"params": [v], **options(k)} for k, v in params.items()]
            )
            for n in range(1, 5):
                for k, v in params.items():
                    g = sample(seed, k, n)
                    v.grad = tensor(g).cuda() if g is not None else None
                    verify_transfer(k, n, v.grad, g)
                opt.step()
                torch.cuda.synchronize()
                state = {}
                for k, v in params.items():
                    a = opt.state[v]
                    steps[k] = int(a["step"].item())
                    state[k] = v, a["exp_avg"], a["exp_avg_sq"]
                record(out, n, KEYS, steps, state)
        else:
            from device85 import validate

            validate("record", os.environ)
            import ttnn as tt

            sim = Path(os.environ["TT_METAL_SIMULATOR"]).resolve()
            require(sha(sim.read_bytes()) == batch.SIM, "sim")
            dev = tt.open_device(device_id=0)
            try:
                require(str(sim) in Path("/proc/self/maps").read_text(), "mapping")
                print("MAPPED", os.getpid(), sim.name, batch.SIM, WRITER)

                def upload(raw):
                    return tt.from_torch(
                        tensor(raw),
                        dtype=tt.float32,
                        layout=tt.TILE_LAYOUT,
                        device=dev,
                        memory_config=tt.DRAM_MEMORY_CONFIG,
                    )

                full = tt.CoreRangeSet(
                    [tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(7, 7))]
                )
                cfg = tt.MemoryConfig(
                    tt.TensorMemoryLayout.HEIGHT_SHARDED,
                    tt.BufferType.L1,
                    tt.ShardSpec(full, (256, 16), tt.ShardOrientation.ROW_MAJOR),
                )
                buf = tt.empty(
                    [64 * 256, 16],
                    dtype=tt.uint32,
                    layout=tt.ROW_MAJOR_LAYOUT,
                    device=dev,
                    memory_config=cfg,
                )
                state = {
                    k: (
                        upload(weights(seed, k)),
                        upload(bytes(4 * batch.words(k))),
                        upload(bytes(4 * batch.words(k))),
                    )
                    for k in KEYS
                }
                for k in KEYS:
                    verify_transfer(k, 0, tt.to_torch(state[k][0]), weights(seed, k))
                for n in range(1, 5):
                    grads = {
                        k: upload(g) if (g := sample(seed, k, n)) is not None else None
                        for k in KEYS
                    }
                    for k, g in grads.items():
                        verify_transfer(
                            k,
                            n,
                            tt.to_torch(g) if g is not None else None,
                            sample(seed, k, n),
                        )
                    count = sum(
                        batch.words(k) // 1024
                        for k, g in grads.items()
                        if g is not None
                    )
                    cores = [tt.CoreCoord(i % 8, i // 8) for i in range(count)]
                    state = batch.launch(
                        tt, dev, buf, cores, state, steps, grads, writer
                    )
                    record(
                        out,
                        n,
                        KEYS,
                        steps,
                        {k: tuple(tt.to_torch(t) for t in state[k]) for k in KEYS},
                    )
            finally:
                tt.close_device(dev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("generate", "g3", "simulate", "cuda"))
    args = parser.parse_args()
    seed = int(Path("seed").read_text())
    require(0 <= seed < 2**128, "seed")
    if args.mode == "generate":
        from fresh100 import generate

        generate(Path(os.environ["G3_BASE"]), seed, Path("new.safetensors"))
    elif args.mode == "g3":
        g3()
    else:
        stress(seed, args.mode)
