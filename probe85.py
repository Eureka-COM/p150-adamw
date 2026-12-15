"""Capture the two AdamW trajectories on the P150 mock, without tensor math."""

import os
from types import SimpleNamespace

from block65 import PARAMS
from descriptor66 import check_update
from mock68 import Forward, bank, guard
from snapshot67 import require, sha

import tiled66


def run(tt, device):
    def empty():
        return {
            k: tt.empty(
                list(shape),
                dtype=tt.float32,
                layout=tt.TILE_LAYOUT,
                device=device,
                memory_config=tt.DRAM_MEMORY_CONFIG,
            )
            for k, (_, _, shape) in PARAMS.items()
        }

    api = Forward(tt)
    rt = SimpleNamespace(tp=1, device=device, ttnn=SimpleNamespace(tt=api))
    print("WRITER", sha(tiled66.source().encode()))
    first = None
    for case, count in (("isolated", 1), ("chain", 100)):
        state = tuple(empty() for _ in range(3))
        for n in range(1, count + 1):
            grad = empty()
            out = tiled66.launch(rt, n, PARAMS, state, grad)
            [(kernel, bindings)] = api.calls
            pages = check_update(
                n,
                tuple(map(bank, state)),
                bank(grad),
                tuple(map(bank, out)),
                (bindings, kernel),
            )
            require(len(pages) == 226 and len(bindings) == 148, "coverage")
            dram = {v.addr: i for i, v in enumerate(bindings) if i != 84}
            require(len(dram) == 147, "alias")
            rows = []
            config = None
            for i in range(64):
                raw = list(kernel.runtime_args[i % 8][i // 8])
                require(len(raw) == 19 and raw[7] == bindings[84].addr, "scratch")
                rows.append([*(dram[a] for a in raw[:7]), 84, *raw[8:12]])
                if config is None:
                    config = raw[12:]
                require(config == raw[12:], "worker config")
            if first is None:
                first = rows
                for i, row in enumerate(rows):
                    print("CORE", i, *row)
            require(rows == first, "worker changed")
            print("CONFIG", case, n, *config, flush=True)
            api.calls.clear()
            state = out
    print("PASS mock only 101 6464 22826")


if __name__ == "__main__":
    guard(os.environ)
    import ttnn

    device = ttnn.open_device(device_id=0)
    try:
        run(ttnn, device)
    finally:
        ttnn.close_device(device)
