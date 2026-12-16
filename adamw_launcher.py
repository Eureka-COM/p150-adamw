"""Official TT-Metal host launcher for the certified FP32 AdamW kernel.

Loads adamw_kernel.cpp (SHA-256 verified) and constructs the mandatory 20-word
runtime argument vector, including the 20th word selecting the execution path:
  - mode="single"  (0): matches torch.optim.AdamW(..., foreach=False, fused=False)
  - mode="foreach" (1): matches torch.optim.AdamW(..., foreach=True,  fused=False)

Step tracking uses binary32 arithmetic (step_f32 / next_step) to match PyTorch's
float32 state["step"] += 1 counter, which saturates at 2**24 = 16,777,216.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNEL_PATH = HERE / "adamw_kernel.cpp"
KERNEL_SHA256 = "81e13e51fdc8a183ad1fb8e592b5a77c3770db14920f7800151cb51071993716"

PATH_SINGLE = 0
PATH_FOREACH = 1
MODES = {"single": PATH_SINGLE, "foreach": PATH_FOREACH}
RUNTIME_ARG_COUNT = 20

TABLES = {k: (k, "d" + k, (1, 1, 256, 128)) for k in ("embed", "head")}


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def step_f32(n: int | float) -> float:
    """Convert a step count to binary32, matching PyTorch float32 state['step']."""
    return struct.unpack("<f", struct.pack("<f", float(n)))[0]


def next_step(step: int | float) -> float:
    """Advance a binary32 step counter by 1.0f (saturates at 2**24)."""
    return step_f32(step_f32(step) + 1.0)


def mode_code(mode: str) -> int:
    """Validate and map path mode ('single' or 'foreach') to its kernel enum value."""
    if mode not in MODES:
        raise ValueError(f"unsupported AdamW path mode: {mode!r} (expected 'single' or 'foreach')")
    return MODES[mode]


def kernel_source(verify_sha256: bool = True) -> str:
    """Return the certified adamw_kernel.cpp source code."""
    data = KERNEL_PATH.read_bytes()
    if verify_sha256:
        digest = hashlib.sha256(data).hexdigest()
        if digest != KERNEL_SHA256:
            raise ValueError(
                f"adamw_kernel.cpp SHA-256 mismatch: got {digest}, expected {KERNEL_SHA256}"
            )
    return data.decode("utf-8")


def coefficients(
    step: int | float,
    *,
    lr: float = 5e-4,
    beta1: float = 0.9,
    beta2: float = 0.99,
    eps: float = 1e-6,
    wd: float = 0.01,
    mode: str = "foreach",
) -> tuple[int, int, int, int, int, int, int, int]:
    """Compute the 8-word optim52::Config tuple (7 FP32 bit patterns + mode word)."""
    mcode = mode_code(mode)
    t = step_f32(step)
    if t <= 0.0:
        raise ValueError(f"step must be positive, got {step!r}")
    bc2_sqrt = (1.0 - beta2**t) ** 0.5
    scale = _f32_bits(bc2_sqrt) if mcode == PATH_FOREACH else _f32_bits(1.0 / bc2_sqrt)
    return (
        _f32_bits(1.0 - beta1),
        _f32_bits(1.0 - beta2),
        _f32_bits(beta2),
        scale,
        _f32_bits(eps),
        _f32_bits(1.0 - wd * lr),
        _f32_bits(-lr / (1.0 - beta1**t)),
        mcode,
    )


def runtime_args(
    addrs7: list[int] | tuple[int, ...],
    scratch_addr: int,
    start: int,
    stop: int,
    height: int,
    width: int,
    step: int | float,
    *,
    lr: float = 5e-4,
    beta1: float = 0.9,
    beta2: float = 0.99,
    eps: float = 1e-6,
    wd: float = 0.01,
    mode: str = "foreach",
) -> list[int]:
    """Build the mandatory 20-word runtime argument list for adamw_kernel.cpp."""
    if len(addrs7) != 7:
        raise ValueError(f"expected 7 tensor addresses (w,m,v,g in; w,m,v out), got {len(addrs7)}")
    cfg = coefficients(step, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, mode=mode)
    args = [
        *[int(a) for a in addrs7],
        int(scratch_addr),
        int(start),
        int(stop),
        int(height),
        int(width),
        *cfg,
    ]
    assert len(args) == RUNTIME_ARG_COUNT
    return args


def schedule(params: dict) -> list[tuple[str, int, int, int, int]]:
    """Assign G3 parameter pages across the 64 (8x8) worker cores."""
    if params == TABLES:
        return [(k, i, i + 1, 256, 128) for k in TABLES for i in range(32)]
    jobs = []
    for name, (_, _, (_, _, h, w)) in params.items():
        pages = ((h + 31) // 32) * ((w + 31) // 32)
        for start in range(0, pages, 4):
            jobs.append((name, start, min(start + 4, pages), h, w))
    if len(jobs) != 64 or sum(end - start for _, start, end, _, _ in jobs) != 226:
        raise ValueError("G3 worker count")
    return jobs


def validate(params: dict, state: tuple, grad: dict) -> None:
    """Verify state and gradient dictionaries match the expected G3 parameter shapes."""
    if len(state) != 3 or (len(params) != 21 and params != TABLES):
        raise ValueError("G3 state")
    for fields in (*state, grad):
        if fields.keys() != params.keys() or any(
            tuple(fields[k].shape) != v[2] for k, v in params.items()
        ):
            raise ValueError("parameter or shape")


def launch(
    rt,
    step: int | float,
    params: dict,
    state: tuple,
    grad: dict,
    *,
    mode: str = "foreach",
    lr: float = 5e-4,
    beta1: float = 0.9,
    beta2: float = 0.99,
    eps: float = 1e-6,
    wd: float = 0.01,
):
    """Launch adamw_kernel.cpp on a 1-chip Blackhole device via TT-Metal generic_op."""
    tt = rt.ttnn.tt
    validate(params, state, grad)
    cfg = coefficients(step, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, mode=mode)
    grid = rt.device.compute_with_storage_grid_size()
    if rt.tp != 1 or grid.x < 8 or grid.y < 8:
        raise ValueError("one chip with 8x8 workers")

    def tensors(banks):
        result = []
        for bank in banks:
            for k, (_, _, shape) in params.items():
                a = bank[k]
                pad = (*shape[:2], *(32 * ((i + 31) // 32) for i in shape[2:]))
                if (
                    a.dtype != tt.float32
                    or a.layout != tt.TILE_LAYOUT
                    or tuple(a.shape) != shape
                    or tuple(a.padded_shape) != pad
                    or a.memory_config() != tt.DRAM_MEMORY_CONFIG
                    or list(tt.TensorAccessorArgs(a).get_compile_time_args()) != [2, 4096]
                ):
                    raise ValueError("G3 DRAM tile " + k)
                result.append(a)
        return result

    inputs = tensors((*state, grad))
    out = tuple({k: tt.empty_like(bank[k]) for k in params} for bank in state)
    outputs = tensors(out)
    if len({a.buffer_address() for a in inputs + outputs}) != 7 * len(params):
        raise ValueError("alias in state")
    cores = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(7, 7))])
    config = tt.MemoryConfig(
        tt.TensorMemoryLayout.HEIGHT_SHARDED,
        tt.BufferType.L1,
        tt.ShardSpec(cores, (256, 16), tt.ShardOrientation.ROW_MAJOR),
    )
    buf = tt.empty(
        [64 * 256, 16],
        dtype=tt.uint32,
        layout=tt.ROW_MAJOR_LAYOUT,
        device=rt.device,
        memory_config=config,
    )
    args = tt.RuntimeArgs()
    for i, (k, first, end, h, w) in enumerate(schedule(params)):
        addr = [bank[k].buffer_address() for bank in (*state, grad, *out)]
        args[i % 8][i // 8] = [
            *addr,
            buf.buffer_address(),
            first,
            end,
            h,
            w,
            *cfg,
        ]
    kernel = tt.KernelDescriptor(
        kernel_source=kernel_source(verify_sha256=True),
        source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cores,
        compile_time_args=[2, 4096],
        runtime_args=args,
        config=tt.WriterConfigDescriptor(),
    )
    tt.generic_op([*inputs, buf, *outputs], tt.ProgramDescriptor(kernels=[kernel]))
    return out
