"""Direct G3 weight consumers for a single Blackhole device."""

from pathlib import Path

import torch

from audit_live import digest, spans
from gradient_pack import SINGLE, descriptors

SHAPES = {
    **SINGLE,
    "proj_out": (2, 128, 128),
    "projection": (1, 128, 544),
    "reverse": (4, 136, 128),
    "short.interp": (4, 1, 1),
    "long.interp": (4, 1, 1),
    "exponent": (8, 64, 1),
    "coefficients": (8, 1, 3),
}


def unpack(rt, source):
    tt = rt.ttnn.tt
    if (
        rt.tp != 1
        or tuple(source.shape) != (1, 1, 448, 448)
        or source.dtype != tt.float32
        or source.layout != tt.TILE_LAYOUT
        or source.memory_config() != tt.DRAM_MEMORY_CONFIG
    ):
        raise ValueError("expected one-chip FP32 tiled weights")
    layout = [(k, a, b) for k, (a, b) in spans().items()]
    descriptors(layout)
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
    data = [source.buffer_address(), work.buffer_address()] + [a for _, a, _ in layout]
    outputs = {}
    params = tt.TensorAccessorArgs(source).get_compile_time_args()
    for name, shape in SHAPES.items():
        v = tt.empty(
            [1, *shape],
            dtype=tt.float32,
            layout=tt.TILE_LAYOUT,
            device=rt.device,
            memory_config=tt.DRAM_MEMORY_CONFIG,
        )
        if tt.TensorAccessorArgs(v).get_compile_time_args() != params:
            raise ValueError("weight page format")
        outputs[name] = v
        data.extend([v.buffer_address(), *shape])
    args = tt.RuntimeArgs()
    args[0][0] = data
    kernel = tt.KernelDescriptor(
        kernel_source=Path(__file__).with_name("weight_reader.cpp").read_text(),
        source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cores,
        compile_time_args=params,
        runtime_args=args,
        config=tt.WriterConfigDescriptor(),
    )
    tt.generic_op(
        [source, work, *outputs.values()], tt.ProgramDescriptor(kernels=[kernel])
    )
    return outputs


class Weights:
    def __init__(self, rt, n, source, expected, origin):
        if origin not in ("seed", "carry") or not 1 <= n <= 100:
            raise ValueError("weight source")
        self.rt, self.n = rt, n
        actual = rt.chips(source).flatten()
        verify(actual, expected)
        if actual.shape != (200704,) or actual[199976:].view(torch.int32).any():
            raise ValueError("weight padding")
        self.values = unpack(rt, source)
        self.saved = {}
        print("WEIGHTS START", n, origin, digest(actual), flush=True)

    def take(self, rt, key, expected):
        if rt is not self.rt or key not in self.values:
            raise ValueError("weight consumer " + key)
        value = self.values.pop(key)
        actual = rt.chips(value)
        verify(actual, expected)
        self.saved[key] = value
        print("WEIGHTS USE", self.n, key, actual.numel(), digest(actual), flush=True)
        return value

    def again(self, rt, key):
        if (
            rt is not self.rt
            or key not in self.saved
            or key not in ("attention_norm.weight", "ffn_norm.weight")
        ):
            raise ValueError("weight reuse")
        print("WEIGHTS REUSE", self.n, key, flush=True)
        return self.saved.pop(key)

    def finish(self):
        if self.values or set(self.saved) != set(SHAPES) - {
            "attention_norm.weight",
            "ffn_norm.weight",
        }:
            raise ValueError("unused weights")
        self.saved.clear()
        print("WEIGHTS DONE", self.n, flush=True)


def verify(actual, expected):
    if (
        actual.dtype != torch.float32
        or expected.dtype != torch.float32
        or actual.shape != expected.shape
        or not torch.isfinite(actual).all()
        or not torch.equal(
            actual.contiguous().view(torch.int32),
            expected.contiguous().view(torch.int32),
        )
    ):
        raise ValueError("device weight mismatch")
