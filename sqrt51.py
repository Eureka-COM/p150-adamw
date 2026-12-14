"""Launch the integer square root on 196 FP32 tiles, one chip."""

from pathlib import Path


def integer_root(tt, device, x):
    if (
        x.dtype != tt.float32
        or x.layout != tt.TILE_LAYOUT
        or list(x.shape) != [1, 1, 448, 448]
        or list(x.padded_shape) != [1, 1, 448, 448]
        or x.memory_config() != tt.DRAM_MEMORY_CONFIG
    ):
        raise ValueError("one-chip FP32 448x448 expected in DRAM")
    core = tt.CoreCoord(0, 0)
    cores = tt.CoreRangeSet([tt.CoreRange(core, core)])
    config = tt.MemoryConfig(
        tt.TensorMemoryLayout.HEIGHT_SHARDED,
        tt.BufferType.L1,
        tt.ShardSpec(cores, (64, 16), tt.ShardOrientation.ROW_MAJOR),
    )
    scratch = tt.empty(
        [64, 16],
        dtype=tt.uint32,
        layout=tt.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=config,
    )
    y = tt.empty_like(x)
    args = tt.RuntimeArgs()
    args[0][0] = [v.buffer_address() for v in (x, y, scratch)]
    params = [
        k for t in (x, y) for k in tt.TensorAccessorArgs(t).get_compile_time_args()
    ]
    if params != [2, 4096, 2, 4096]:
        raise ValueError(f"unexpected DRAM descriptors {params}")
    kernel = tt.KernelDescriptor(
        kernel_source=Path(__file__).with_suffix(".cpp").read_text(),
        source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cores,
        compile_time_args=params,
        runtime_args=args,
        config=tt.WriterConfigDescriptor(),
    )
    tt.generic_op([x, scratch, y], tt.ProgramDescriptor(kernels=[kernel]))
    return y
