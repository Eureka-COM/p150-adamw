"""Check the real TT-NN descriptor bindings with synthetic addresses. No device."""

import os
from itertools import count
from types import SimpleNamespace

from adam52 import coefficients, integer_update, source


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def inspect(tt):
    counter = count(1)
    captured = []

    class Tensor:
        dtype = tt.float32
        layout = tt.TILE_LAYOUT
        shape = padded_shape = (1, 1, 448, 448)

        def __init__(self):
            self.address = next(counter) * 0x10000

        def buffer_address(self):
            return self.address

        def memory_config(self):
            return tt.DRAM_MEMORY_CONFIG

    class DescriptorOnly:
        def __getattr__(self, k):
            return getattr(tt, k)

        @staticmethod
        def empty(shape, *, dtype, layout, device, memory_config):
            require(
                shape == [12544, 16]
                and dtype == tt.uint32
                and layout == tt.ROW_MAJOR_LAYOUT,
                "scratch",
            )
            spec = memory_config.shard_spec
            require(
                list(spec.shape) == [256, 16] and spec.grid.num_cores() == 49,
                "L1 shards",
            )
            return Tensor()

        @staticmethod
        def empty_like(_):
            return Tensor()

        @staticmethod
        def TensorAccessorArgs(t):
            return SimpleNamespace(get_compile_time_args=lambda: [2, 4096])

        @staticmethod
        def generic_op(values, program):
            captured.append((values, program))

    device = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=7, y=7)
    )
    inputs = tuple(Tensor() for _ in range(4))
    result = integer_update(DescriptorOnly(), device, 71, inputs[:3], inputs[3])
    [(values, program)] = captured
    require(tuple(values[:4]) == inputs and tuple(values[5:]) == result, "buffers")
    [k] = program.kernels
    require(
        k.kernel_source == source() and list(k.compile_time_args) == [2, 4096], "source"
    )
    require(k.core_ranges.num_cores() == 49, "cores")
    args = k.runtime_args
    seen = []
    for x in range(7):
        for y in range(7):
            row = list(args[x][y])
            require(
                row[:8] == [i * 0x10000 for i in (1, 2, 3, 4, 6, 7, 8, 5)],
                "address order",
            )
            require(
                row[8] == 4 * (x + 7 * y) and tuple(row[9:]) == coefficients(71),
                "schedule",
            )
            seen.extend(range(row[8], row[8] + 4))
    require(sorted(seen) == list(range(196)), "missing or repeated pages")
    print("PASS descriptors 49 cores 196 pages 16 args 16384 scratch bytes per core")
    print("NO DEVICE synthetic addresses and DRAM accessor metadata")


if __name__ == "__main__":
    require(
        not os.getenv("TT_METAL_SIMULATOR") and os.getenv("CUDA_VISIBLE_DEVICES") == "",
        "metadata only",
    )
    import ttnn

    inspect(ttnn)
