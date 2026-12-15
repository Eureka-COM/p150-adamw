"""Continue a sealed step-50 checkpoint in a new TT process with readbacks."""

import os
import struct
from pathlib import Path

from snapshot67 import require, sha

import batch103
import boundary105
from holdout104 import verify_transfer
from readback107 import modules
from regression105 import CANDIDATE

SNAP = "e272aad93d66df3c7a5c51a82ea671b1e062ac52e37166d0db87670b539f7cf9"


def restore(data):
    require(
        len(data) == 12292
        and sha(data) == SNAP
        and struct.unpack_from("<I", data)[0] == 50,
        "snapshot",
    )
    return [data[i : i + 4096] for i in range(4, len(data), 4096)]


def run():
    from device85 import validate

    validate("record", os.environ)
    import ttnn as tt

    blob = Path("step50.bin").read_bytes()
    fields = restore(blob)
    writer = boundary105.writer_source()
    sim = Path(os.environ["TT_METAL_SIMULATOR"]).resolve()
    require(
        sha(writer.encode()) == CANDIDATE and sha(sim.read_bytes()) == batch103.SIM,
        "pins",
    )
    dev = tt.open_device(device_id=0)
    try:
        require(str(sim) in Path("/proc/self/maps").read_text(), "mapped")
        print("MAPPED", os.getpid(), batch103.SIM, CANDIDATE)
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

        def send(tag, n, raw):
            t = tt.from_torch(
                batch103.tensor(raw),
                dtype=tt.float32,
                layout=tt.TILE_LAYOUT,
                device=dev,
                memory_config=tt.DRAM_MEMORY_CONFIG,
            )
            verify_transfer(tag, n, tt.to_torch(t), raw)
            return t

        steps = {"long": 50}
        state = {
            "long": tuple(send(f, 50, v) for f, v in zip("wmv", fields, strict=True))
        }
        with Path("restart.bin").open("xb") as dest:
            for n in range(51, 101):
                grads = {"long": send("g", n, batch103.gradient("long", n))}
                state = batch103.launch(
                    tt, dev, buf, [tt.CoreCoord(0, 0)], state, steps, grads, writer
                )
                cpu = {"long": tuple(tt.to_torch(t) for t in state["long"])}
                batch103.record(dest, n, ["long"], steps, cpu)
    finally:
        tt.close_device(dev)
    modules()
    print("FINISHED", "resume")


if __name__ == "__main__":
    run()
