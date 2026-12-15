"""G3 state retained in the 21 parameter layouts used by block65."""

from pathlib import Path

import adam52


def source():
    body, sep, _ = adam52.source().partition(
        "#ifdef __CUDACC__\nusing namespace optim52;"
    )
    if not sep or body.count("A52 State step52(") != 1:
        raise ValueError("AdamW source")
    return body + Path(__file__).with_suffix(".cpp").read_text()


TABLES = {k: (k, "d" + k, (1, 1, 256, 128)) for k in ("embed", "head")}


def schedule(params):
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


def validate(params, state, grad):
    if len(state) != 3 or (len(params) != 21 and params != TABLES):
        raise ValueError("G3 state")
    for fields in (*state, grad):
        if fields.keys() != params.keys() or any(
            tuple(fields[k].shape) != v[2] for k, v in params.items()
        ):
            raise ValueError("parameter or shape")


def launch(rt, n, params, state, grad):
    tt = rt.ttnn.tt
    validate(params, state, grad)
    constants = adam52.coefficients(n)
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
                    or list(tt.TensorAccessorArgs(a).get_compile_time_args())
                    != [2, 4096]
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
            *constants,
        ]
    kernel = tt.KernelDescriptor(
        kernel_source=source(),
        source_type=tt.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cores,
        compile_time_args=[2, 4096],
        runtime_args=args,
        config=tt.WriterConfigDescriptor(),
    )
    tt.generic_op([*inputs, buf, *outputs], tt.ProgramDescriptor(kernels=[kernel]))
    return out


if __name__ == "__main__":
    print(source(), end="")
