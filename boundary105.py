"""Predeclared AdamW edge cases. Only the CUDA worker uses PyTorch's optimizer."""

import argparse
import hashlib
import os
import struct
from pathlib import Path

from snapshot67 import require, sha

import batch103 as batch
import special103
from holdout104 import WRITER, verify_transfer

SIZE = 4096
SIGN = 0x80000000
CASES = {
    "base": (0.9, 0.99),
    "beta0": (0.0, 0.99),
    "beta_quarter": (0.25, 0.99),
    "beta_below": (0.5 - 2**-24, 0.99),
    "beta_half": (0.5, 0.99),
    "beta_above": (0.5 + 2**-24, 0.99),
    "beta_high": (1 - 2**-18, 0.99),
    "beta2_zero": (0.9, 0.0),
    "v_boundary": (0.9, 0.99),
    "v_long": (0.9, 0.999),
    "sign0": (0.0, 0.99),
    "sign_half": (0.5, 0.99),
    "sign_base": (0.9, 0.99),
    "eps_zero": (0.9, 0.99),
    "nonfinite": (0.0, 0.99),
    "nonfinite_base": (0.9, 0.99),
}
LABELS = tuple(f"{group}_{name}" for group in ("A", "B") for name in CASES)


def config(k):
    name = k[2:]
    return 5e-4, *CASES[name], (0.0 if name == "eps_zero" else 1e-6), 0.01


def writer_source():
    src = special103.source()
    require(sha(src.encode()) == WRITER, "103 pin")
    old = "const uint32_t m = mac(mac(g, one, a.m ^ sign), k.mix, a.m);"
    new = """const uint32_t delta = mac(g, one, a.m ^ sign);
    // Form the interpolation from the closer endpoint to limit cancellation.
    const uint32_t m = k.mix < 0x3f000000u
        ? mac(delta, k.mix, a.m)
        : mac(delta ^ sign, mac(k.mix ^ sign, one, one), g);"""
    require(src.count(old) == 1, "anchor")
    return src.replace(old, new)


def word(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def vector(seed, k, n):
    name = k[2:]
    random = hashlib.shake_256(f"{seed}/{k}/{n}".encode()).digest(SIZE)
    out = []
    for i, (r,) in enumerate(struct.iter_unpack("<I", random)):
        sign = r & SIGN
        mant = r & 0x7FFFFF
        j = i if k[0] == "A" else i + 3
        if n == 0:
            w = (
                (i % 2) * SIGN
                if name.startswith("sign")
                else sign | ((119 + (r >> 23) % 10) << 23) | mant
            )
            m = SIGN if name.startswith("sign") and (i // 2) % 2 else 0
            out.append((w, m, 0))
            continue
        if name.startswith("sign"):
            u = SIGN if ((i // 4) >> (n - 1)) % 2 else 0
        elif name.startswith("v_"):
            # Neighbours of 0.5, 1 and 2 ULP of v at the first update.
            if i < 4:
                u = word(2.0 ** (-72 + i % 2)) | ((i // 2) * SIGN)
            else:
                fraction = (0.5, 1, 2, 4, 8, 16, 32, 64)[j % 8]
                base = word((2.0**-149 * fraction / (1.0 - CASES[name][1])) ** 0.5)
                u = sign | (base + (r % 65) - 32)
        elif name == "eps_zero":
            u = sign if j % 2 else sign | ((90 + r % 36) << 23) | mant
        elif name.startswith("nonfinite") and n == 2 and i % 4:
            u = sign | (0x7F800000, 0x7FC00000 | mant, 0x7F7FFFFF)[j % 3]
        elif i < 4:
            u = word((1.0, 2.0**-30, -1.0, -(2.0**-30))[n - 1]) | ((i % 2) * SIGN)
        else:
            lo = (120, 65, 99, 86)[n - 1]
            u = sign | ((lo + (r >> 23) % 15) << 23) | mant
        out.append(u)
    if n == 0:
        return tuple(struct.pack("<1024I", *xs) for xs in zip(*out, strict=True))
    return struct.pack("<1024I", *out)


def gpu(folder, seed):
    from reference_worker import idle

    print("IDLE", idle())
    import torch

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "visibility")
    torch.cuda.set_per_process_memory_fraction(0.10)
    torch.use_deterministic_algorithms(True)
    require(torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 5090", "device")
    print("GPU", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
    param = {
        k: torch.nn.Parameter(batch.tensor(vector(seed, k, 0)[0]).cuda())
        for k in LABELS
    }
    opt = torch.optim.AdamW(
        [{"params": [p], **batch.options(k)} for k, p in param.items()]
    )
    for k, p in param.items():
        w, m, v = vector(seed, k, 0)
        st = opt.state[p]
        st.update(
            step=torch.tensor(0.0),
            exp_avg=batch.tensor(m).cuda(),
            exp_avg_sq=batch.tensor(v).cuda(),
        )
        for tag, x, raw in zip(
            "wmv", (p, st["exp_avg"], st["exp_avg_sq"]), (w, m, v), strict=True
        ):
            verify_transfer(k + "." + tag, 0, x, raw)
    with (folder / "states.bin").open("xb") as file:
        for n in range(1, 5):
            for k, p in param.items():
                g = vector(seed, k, n)
                p.grad = batch.tensor(g).cuda()
                verify_transfer(k, n, p.grad, g)
            opt.step()
            torch.cuda.synchronize()
            steps = {k: int(opt.state[p]["step"].item()) for k, p in param.items()}
            state = {
                k: (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])
                for k, p in param.items()
            }
            batch.record(file, n, LABELS, steps, state)


def simulate(folder, seed):
    from device85 import validate

    validate("record", os.environ)
    import ttnn as tt

    sim = Path(os.environ["TT_METAL_SIMULATOR"]).resolve()
    require(sha(sim.read_bytes()) == batch.SIM, "sim")
    dev = tt.open_device(device_id=0)
    try:
        require(str(sim) in Path("/proc/self/maps").read_text(), "mapping")
        print("MAPPED", os.getpid(), sim.name, batch.SIM)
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
            device=dev,
            memory_config=cfg,
        )
        cores = [tt.CoreCoord(i % 8, i // 8) for i in range(len(LABELS))]

        def send(k, n, raw):
            t = tt.from_torch(
                batch.tensor(raw),
                dtype=tt.float32,
                layout=tt.TILE_LAYOUT,
                device=dev,
                memory_config=tt.DRAM_MEMORY_CONFIG,
            )
            verify_transfer(k, n, tt.to_torch(t), raw)
            return t

        for name, writer in [
            ("old", special103.source()),
            ("candidate", writer_source()),
        ]:
            print("WRITER", name, sha(writer.encode()))
            state = {
                k: tuple(
                    send(k + "." + tag, 0, raw)
                    for tag, raw in zip("wmv", vector(seed, k, 0), strict=True)
                )
                for k in LABELS
            }
            steps = dict.fromkeys(LABELS, 0)
            with (folder / (name + ".bin")).open("xb") as file:
                for n in range(1, 5):
                    grads = {k: send(k, n, vector(seed, k, n)) for k in LABELS}
                    state = batch.launch(
                        tt, dev, buf, cores, state, steps, grads, writer
                    )
                    cpu = {
                        k: tuple(tt.to_torch(v) for v in bank)
                        for k, bank in state.items()
                    }
                    batch.record(file, n, LABELS, steps, cpu)
    finally:
        tt.close_device(dev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("simulate", "gpu"))
    mode = parser.parse_args().mode
    seed = int(Path("seed").read_text())
    require(0 <= seed < 2**128, "seed")
    batch.ALT.update({k: config(k) for k in LABELS})
    folder = Path(mode)
    folder.mkdir()
    (simulate if mode == "simulate" else gpu)(folder, seed)
    print("DONE", mode)
