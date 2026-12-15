"""Additional optimizer-only diagnostic. Extract only initial weights and gradients."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from audit_norm50 import tensors
from snapshot67 import SIZE, WIDTH, require, sha

import special103
import tiled66
from holdout104 import WRITER
from zero102 import PARAMS, SIM, arrays


def extract(fixture, standard):
    require(
        sha(fixture)
        == "19b3220b61d3ff2172cabe2f65655300ac44de6bf0059d78bf2fb4d7e7604e38",
        "fixture",
    )
    require(
        sha(standard)
        == "d58d5f13a7b4a61bcc813e3775513c710f707ffe8d665723830511099a6a0595"
        and len(standard) == 8 * WIDTH,
        "standard",
    )
    a = tensors(fixture)
    weights = b"".join(a[k][1] for k in PARAMS)
    require(len(weights) == SIZE, "weights")
    return weights + b"".join(
        standard[n * WIDTH - 4 * SIZE : n * WIDTH - 3 * SIZE] for n in range(1, 9)
    )


def run(data):
    from device85 import validate

    validate("record", os.environ)
    require(len(data) == 9 * SIZE, "input")
    sim = Path(os.environ["TT_METAL_SIMULATOR"]).resolve()
    writer = special103.source()
    require(sha(sim.read_bytes()) == SIM and sha(writer.encode()) == WRITER, "pins")
    import ttnn as tt

    dev = tt.open_device(device_id=0)
    original = tiled66.source
    try:
        tiled66.source = lambda: writer
        require(str(sim) in Path("/proc/self/maps").read_text(), "mapped")
        print("MAPPED", os.getpid(), SIM, WRITER)
        rt = SimpleNamespace(device=dev, tp=1, ttnn=SimpleNamespace(tt=tt))

        def read(bank):
            return b"".join(
                tt.to_torch(bank[k]).contiguous().numpy().tobytes() for k in PARAMS
            )

        def send(raw):
            bank = {
                k: tt.from_torch(
                    x,
                    dtype=tt.float32,
                    layout=tt.TILE_LAYOUT,
                    device=dev,
                    memory_config=tt.DRAM_MEMORY_CONFIG,
                )
                for k, x in arrays(raw).items()
            }
            require(read(bank) == raw, "transfer")
            print("READBACK", sha(raw))
            return bank

        state = (send(data[:SIZE]), send(bytes(SIZE)), send(bytes(SIZE)))
        with Path("states.bin").open("xb") as out:
            for n in range(1, 9):
                grad = send(data[n * SIZE : (n + 1) * SIZE])
                state = tiled66.launch(rt, n, PARAMS, state, grad)
                saved = b"".join(read(bank) for bank in state)
                require(len(saved) == 3 * SIZE, "length")
                out.write(saved)
                print("STEP", n, sha(saved), flush=True)
    finally:
        tiled66.source = original
        tt.close_device(dev)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", type=Path)
    root = p.parse_args().extract
    path = Path("inputs.bin")
    if root:
        data = extract(
            (root / "new.safetensors").read_bytes(),
            (root / "standard.bin").read_bytes(),
        )
        with path.open("xb") as f:
            f.write(data)
        print("INPUTS", sha(data))
    else:
        run(path.read_bytes())
