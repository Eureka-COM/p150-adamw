"""Run step 2 of G3 with beta1=.25, seeded exclusively from saved TT gradients."""

import argparse
import struct
from pathlib import Path

import audit90
import stream99
import whole96 as graph
from audit_norm50 import tensors
from snapshot67 import SIZE, require, sha, split

import adam52
import boundary105
import pages85
import tiled66
from regression105 import CANDIDATE

FIXTURE = "19b3220b61d3ff2172cabe2f65655300ac44de6bf0059d78bf2fb4d7e7604e38"
TT1 = "8b796d6f4aefa0efa377c27a08c71157d062b0f612f1e5357091075f54a3294c"
BETA = 0.25


def coeff(step):
    require(1 <= step <= 8, "step")
    return struct.unpack(
        "<7I",
        struct.pack(
            "<7f",
            0.75,
            0.01,
            0.99,
            (1 - 0.99**step) ** (-0.5),
            1e-6,
            0.999995,
            -5e-4 / (1 - BETA**step),
        ),
    )


def first(fixture, raw):
    require(sha(fixture) == FIXTURE and sha(raw) == TT1, "first TT step")
    src = tensors(fixture)
    w = b"".join(src[k][1] for k in graph.WEIGHTS)
    state = audit90.unpack(raw[: -3 * SIZE], graph.FIELDS, graph.DIMS)
    g = b"".join(state[k] for k in graph.GRADS)
    require(len(w) == len(g) == SIZE, "length")
    return w, g


def warmup():
    import os
    from types import SimpleNamespace

    from device85 import validate
    from zero102 import PARAMS, SIM, arrays

    validate("record", os.environ)
    w, g = first(Path("new.safetensors").read_bytes(), Path("tt1.bin").read_bytes())
    import ttnn as tt

    sim = Path(os.environ["TT_METAL_SIMULATOR"]).resolve()
    writer = boundary105.writer_source()
    require(sha(writer.encode()) == CANDIDATE and sha(sim.read_bytes()) == SIM, "pins")
    dev = tt.open_device(device_id=0)
    orig = (tiled66.source, adam52.coefficients)
    try:
        require(str(sim) in Path("/proc/self/maps").read_text(), "mapping")
        print("MAPPED", os.getpid(), SIM, CANDIDATE)
        rt = SimpleNamespace(device=dev, tp=1, ttnn=SimpleNamespace(tt=tt))
        tiled66.source = lambda: writer
        adam52.coefficients = coeff

        def read(bank):
            return b"".join(
                tt.to_torch(bank[k]).contiguous().numpy().tobytes() for k in PARAMS
            )

        def send(data):
            bank = {
                k: tt.from_torch(
                    x,
                    dtype=tt.float32,
                    layout=tt.TILE_LAYOUT,
                    device=dev,
                    memory_config=tt.DRAM_MEMORY_CONFIG,
                )
                for k, x in arrays(data).items()
            }
            require(read(bank) == data, "transfer")
            print("TRANSFER", sha(data))
            return bank

        state = (send(w), send(bytes(SIZE)), send(bytes(SIZE)))
        updated = tiled66.launch(rt, 1, PARAMS, state, send(g))
        raw = b"".join(read(bank) for bank in updated)
        require(len(raw) == 3 * SIZE, "state")
        with Path("warm.bin").open("xb") as f:
            f.write(raw)
        print("WARM", sha(raw), *coeff(1))
    finally:
        tiled66.source, adam52.coefficients = orig
        tt.close_device(dev)


def second():
    import device88

    original = (
        tiled66.source,
        adam52.coefficients,
        pages85.capture,
        stream99.PIN,
        stream99.initial,
        stream99.batch,
    )
    writer = boundary105.writer_source()
    require(sha(writer.encode()) == CANDIDATE, "writer")
    warm = Path("warm.bin").read_bytes()
    require(len(warm) == 3 * SIZE, "warm")

    # The one-step recorder numbers its local call 1. Bind the next real batch,
    # coefficients and optimizer argument verifier to the same absolute step 2.
    def next_coeff(n):
        require(n == 1, "local step")
        return coeff(2)

    def capture(lines):
        cores, configs = original[2](lines)
        configs[1] = next_coeff(1)
        return cores, configs

    def init(data):
        require(sha(data) == FIXTURE, "fixture")
        return split(warm)

    def second_batch(data, n):
        require(n == 1, "local step")
        return original[5](data, 2)

    try:
        tiled66.source = lambda: writer
        adam52.coefficients = next_coeff
        pages85.capture = capture
        stream99.PIN = FIXTURE
        stream99.initial = init
        stream99.batch = second_batch
        print("ABSOLUTE", 2, sha(warm), CANDIDATE, *coeff(2))
        device88.run(
            Path("new.safetensors"), 1, Path("output"), graph, varying=True, second=True
        )
    finally:
        (
            tiled66.source,
            adam52.coefficients,
            pages85.capture,
            stream99.PIN,
            stream99.initial,
            stream99.batch,
        ) = original


def gpu(base):
    import fresh100
    import train67

    orig = train67.OPT
    require(orig["betas"] == (0.9, 0.99), "base")
    try:
        train67.OPT = {**orig, "betas": (BETA, 0.99)}
        print("OPT", train67.OPT)
        fresh100.reference(base, Path("new.safetensors"), FIXTURE)
    finally:
        train67.OPT = orig


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["warm", "second", "gpu"])
    p.add_argument("--base", type=Path)
    args = p.parse_args()
    if args.mode == "gpu":
        gpu(args.base)
    elif args.mode == "warm":
        warmup()
    else:
        second()
    print("COMPLETE", args.mode)
