"""Diagnostic only: change just the writer at the same second-step operands."""

import os
from pathlib import Path
from types import SimpleNamespace

from snapshot67 import SIZE, WIDTH, require, sha

import adam52
import boundary105
import integration106
import special103
import tiled66
from device85 import validate
from holdout104 import WRITER
from modelcheck106 import REFERENCE
from regression105 import CANDIDATE
from zero102 import PARAMS, SIM, arrays

WARM = "efe9e173e97150e3b88b0d9ab96e8bfa9101f701713d11706a18faea91e3cb08"


def extract(raw):
    require(sha(raw) == REFERENCE, "reference")
    return raw[2 * WIDTH - 4 * SIZE : 2 * WIDTH - 3 * SIZE]


def run():
    validate("record", os.environ)
    import ttnn as tt

    warm = Path("warm.bin").read_bytes()
    grad = Path("gradient.bin").read_bytes()
    require(sha(warm) == WARM and len(grad) == SIZE, "operands")
    sim = Path(os.environ["TT_METAL_SIMULATOR"]).resolve()
    require(sha(sim.read_bytes()) == SIM, "device")
    old = tiled66.source, adam52.coefficients
    dev = tt.open_device(device_id=0)
    try:
        require(str(sim) in Path("/proc/self/maps").read_text(), "mapping")
        print("MAPPED", os.getpid(), SIM)
        rt = SimpleNamespace(device=dev, tp=1, ttnn=SimpleNamespace(tt=tt))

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

        sources = (
            ("old", special103.source(), WRITER),
            ("candidate", boundary105.writer_source(), CANDIDATE),
        )
        adam52.coefficients = integration106.coeff
        for label, writer, pin in sources:
            require(sha(writer.encode()) == pin, "writer")
            tiled66.source = lambda writer=writer: writer
            state = tuple(send(warm[i : i + SIZE]) for i in range(0, len(warm), SIZE))
            result = tiled66.launch(rt, 2, PARAMS, state, send(grad))
            data = b"".join(read(b) for b in result)
            require(len(data) == 3 * SIZE, "width")
            with Path(label + ".bin").open("xb") as f:
                f.write(data)
            print("RESULT", label, pin, sha(data), flush=True)
    finally:
        tiled66.source, adam52.coefficients = old
        tt.close_device(dev)
    print("DONE paired")


if __name__ == "__main__":
    run()
