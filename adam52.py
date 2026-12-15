"""One G3 AdamW update per launch. No state readback in this function."""

import struct
from pathlib import Path


def source():
    here = Path(__file__).resolve().parent
    shared, separator, _ = (
        (here / "sqrt51.cpp").read_text().partition("#ifdef __CUDACC__\n__global__")
    )
    if not separator or shared.count("uint32_t sqrt_bits(") != 1:
        raise ValueError("missing shared square root")
    return shared + (here / "adam52.cpp").read_text()


def coefficients(n):
    if type(n) is not int or not 1 <= n <= 100:
        raise ValueError("G3 update 1 to 100")
    values = (
        0.1,
        0.01,
        0.99,
        1 / (1 - 0.99**n) ** 0.5,
        1e-6,
        1 - 5e-4 * 0.01,
        -5e-4 / (1 - 0.9**n),
    )
    return struct.unpack("<7I", struct.pack("<7f", *values))


def pages():
    for y in range(7):
        for x in range(7):
            yield x, y, 4 * (y * 7 + x)


def integer_update(tt, device, n, state, g):
    values = (*state, g)
    if len(values) != 4 or any(
        a.dtype != tt.float32
        or a.layout != tt.TILE_LAYOUT
        or list(a.shape) != [1, 1, 448, 448]
        or list(a.padded_shape) != [1, 1, 448, 448]
        or a.memory_config() != tt.DRAM_MEMORY_CONFIG
        for a in values
    ):
        raise ValueError("G3 FP32 DRAM tiles")
    constants = coefficients(n)
    grid = device.compute_with_storage_grid_size()
    if grid.x < 7 or grid.y < 7:
        raise ValueError("requires a 7 by 7 worker grid")
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(6, 6))])
    config = tt.MemoryConfig(
        tt.TensorMemoryLayout.HEIGHT_SHARDED,
        tt.BufferType.L1,
        tt.ShardSpec(cores, (256, 16), tt.ShardOrientation.ROW_MAJOR),
    )
    scratch = tt.empty(
        [49 * 256, 16],
        dtype=tt.uint32,
        layout=tt.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=config,
    )
    out = tuple(tt.empty_like(t) for t in state)
    if any(
        list(tt.TensorAccessorArgs(a).get_compile_time_args()) != [2, 4096]
        for a in (*values, *out)
    ):
        raise ValueError("DRAM page format")
    addresses = [a.buffer_address() for a in (*values, *out, scratch)]
    args = tt.RuntimeArgs()
    for x, y, first in pages():
        args[x][y] = [*addresses, first, *constants]
    kernel = tt.KernelDescriptor(
        kernel_source=source(),
        source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cores,
        compile_time_args=[2, 4096],
        runtime_args=args,
        config=tt.WriterConfigDescriptor(),
    )
    tt.generic_op([*values, scratch, *out], tt.ProgramDescriptor(kernels=[kernel]))
    return out


if __name__ == "__main__":
    print(source(), end="")
