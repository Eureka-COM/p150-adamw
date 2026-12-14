"""Pack 13 G3 gradient buffers into one AdamW input, on one simulated chip."""

from pathlib import Path

import torch

MEMORY = {
    "value_interp": (4, 1, 1),
    "bandwidth_bias": (4, 1, 1),
    "bandwidth_scale": (4, 1, 1),
    "bandwidth_exponent": (4, 1, 1),
    "value_scale": (4, 1, 1),
    "proj_kf.weight": (1, 136, 128),
    "proj_v.weight": (1, 132, 128),
    "proj_out.weight": (1, 128, 128),
}
SINGLE = {
    "attention_norm.weight": (1, 1, 128),
    "feed_forward.w1.weight": (1, 256, 128),
    "feed_forward.w3.weight": (1, 256, 128),
    "feed_forward.w2.weight": (1, 128, 256),
    "ffn_norm.weight": (1, 1, 128),
}
SHAPES = {k: (1, 2 * b, h, w) for k, (b, h, w) in MEMORY.items()} | {
    k: (1, *s) for k, s in SINGLE.items()
}


def descriptors(spans):
    expected = []
    start = 0
    rows = []
    for prefix, specs, half in (
        ("short_memory.", MEMORY, 0),
        ("long_memory.", MEMORY, 1),
        ("", SINGLE, 0),
    ):
        for key, (b, h, w) in specs.items():
            end = start + b * h * w
            expected.append((prefix + key, start, end))
            rows.append(
                (key, start, end, w, half * b * ((h + 31) // 32) * ((w + 31) // 32))
            )
            start = end
    if list(spans) != expected or start != 199976:
        raise ValueError("gradient spans")
    return rows


class Gradients:
    def __init__(self, rt, n):
        self.rt, self.n = rt, n
        self.values = {}
        self.used = False

    def add(self, key, v):
        if (
            self.used
            or key not in SHAPES
            or key in self.values
            or isinstance(v, torch.Tensor)
            or tuple(v.shape) != SHAPES[key]
        ):
            raise ValueError("gradient buffer " + key)
        self.values[key] = v

    def pack(self, rt, n, spans):
        if (
            self.used
            or rt is not self.rt
            or n != self.n
            or self.values.keys() != SHAPES.keys()
        ):
            raise ValueError("gradient inventory")
        rows = descriptors(spans)
        tt = rt.ttnn.tt
        inputs = list(self.values.values())
        if any(
            v.dtype != tt.float32
            or v.layout != tt.TILE_LAYOUT
            or v.memory_config() != tt.DRAM_MEMORY_CONFIG
            for v in inputs
        ):
            raise ValueError("gradient storage")
        if len({v.buffer_address() for v in inputs}) != len(inputs):
            raise ValueError("overlapping gradients")
        core = tt.CoreCoord(0, 0)
        cores = tt.CoreRangeSet([tt.CoreRange(core, core)])
        config = tt.MemoryConfig(
            tt.TensorMemoryLayout.HEIGHT_SHARDED,
            tt.BufferType.L1,
            tt.ShardSpec(cores, (128, 16), tt.ShardOrientation.ROW_MAJOR),
        )
        work = tt.from_torch(
            torch.zeros(128, 16, dtype=torch.int32),
            dtype=tt.uint32,
            device=rt.device,
            layout=tt.ROW_MAJOR_LAYOUT,
            memory_config=config,
        )
        y = tt.empty(
            [1, 1, 448, 448],
            dtype=tt.float32,
            layout=tt.TILE_LAYOUT,
            device=rt.device,
            memory_config=tt.DRAM_MEMORY_CONFIG,
        )
        params = tt.TensorAccessorArgs(y).get_compile_time_args()
        if any(
            tt.TensorAccessorArgs(v).get_compile_time_args() != params for v in inputs
        ):
            raise ValueError("gradient page format")
        args = tt.RuntimeArgs()
        data = [y.buffer_address(), work.buffer_address()]
        for key, start, end, width, offset in rows:
            data.extend([self.values[key].buffer_address(), start, end, width, offset])
        args[0][0] = data
        kernel = tt.KernelDescriptor(
            kernel_source=Path(__file__).with_name("gradient_reader.cpp").read_text(),
            source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores,
            compile_time_args=params,
            runtime_args=args,
            config=tt.WriterConfigDescriptor(),
        )
        tt.generic_op([*inputs, work, y], tt.ProgramDescriptor(kernels=[kernel]))
        self.used = True
        self.values.clear()
        return y
