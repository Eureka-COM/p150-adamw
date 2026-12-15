"""Replay the TT AdamW writer on RTX. Consume only weights and frozen gradients."""

import ctypes as c
import os
import sys
import time
from pathlib import Path

import torch
from reference_worker import idle
from snapshot67 import require, sha

import pages85 as spec
from serial85 import source


def indices():
    positions = []
    start = 0
    for (h, w), pages in zip(spec.SHAPES, spec.SIZES, strict=True):
        for i in range(h):
            for j in range(w):
                page = (i // 32) * ((w + 31) // 32) + j // 32
                face = ((i // 16) % 2) * 2 + (j // 16) % 2
                positions.append(
                    1024 * (start + page) + 256 * face + 16 * (i % 16) + j % 16
                )
        start += pages
    require(
        len(set(positions)) == len(positions) == spec.N
        and max(positions) < spec.BANK // 4,
        "mapping",
    )
    return torch.tensor(positions, dtype=torch.int64, device="cuda")


def launch():
    require(Path("serial85.cu").read_bytes() == source().encode(), "writer")
    fn = c.CDLL(str(Path("libserial85.so").resolve())).update85
    fn.argtypes = [c.c_void_p] * 7
    fn.restype = c.c_int
    return fn


@torch.no_grad()
def run(role, token, path):
    require(role == "full" and os.getenv("CUDA_VISIBLE_DEVICES") == "0", "device")
    print("IDLE", idle())
    torch.cuda.set_per_process_memory_fraction(0.1)
    torch.use_deterministic_algorithms(True)
    print(
        "PROCESS",
        role,
        os.getpid(),
        token,
        torch.__version__,
        torch.version.cuda,
        torch.cuda.get_device_name(),
    )
    data, isolated = spec.inputs(Path(path), Path("isolated85.bin"))
    slots = Path("slots85.log").read_bytes()
    cores, configs = spec.capture(slots.decode().splitlines())
    print("INPUT", spec.INPUT, spec.GRAD, sha(slots))
    fn = launch()
    positions = indices()

    def pack_bank(b):
        # A quiet NaN fills every input location outside the active spans.
        dest = torch.full(
            (spec.BANK // 4,), 0x7FC00000, dtype=torch.int32, device="cuda"
        )
        if b is None:
            dest[positions] = 0
        else:
            dest[positions] = torch.frombuffer(bytearray(b), dtype=torch.int32).cuda()
        return dest

    with (
        Path("states85.bin").open("xb") as saved,
        Path("events85.bin").open("xb") as log,
    ):
        for (case, n), config in zip(spec.CASES, configs, strict=True):
            start = time.monotonic()
            if n == 1:
                state = torch.stack(
                    [pack_bank(data[: spec.SIZE]), pack_bank(None), pack_bank(None)]
                )
            raw = (
                isolated
                if case == "isolated"
                else data[n * spec.SIZE : (n + 1) * spec.SIZE]
            )
            grad = pack_bank(raw)
            out = torch.full_like(state, 0x7FC00000)
            work = torch.full((64, 4096), 0x7FC00000, dtype=torch.int32, device="cuda")
            args = torch.tensor(
                [row + config for row in cores], dtype=torch.uint32, device="cuda"
            )
            events = torch.zeros((64, 40), dtype=torch.int32, device="cuda")
            require(
                fn(
                    *(x.data_ptr() for x in (state, grad, out, work, events, args)),
                    torch.cuda.current_stream().cuda_stream,
                )
                == 0,
                "launch",
            )
            trace = events.cpu().numpy().tobytes()
            require(trace == spec.events(), "page sequence")
            require(
                torch.isfinite(out.view(torch.float32)).all(), "invalid or unwritten"
            )
            state = out
            block = state.cpu().numpy().tobytes()
            log.write(trace)
            saved.write(block)
            saved.flush()
            print("STEP", case, n, sha(raw), sha(block), sha(trace), flush=True)
            time.sleep(max(0.055, 3 * (time.monotonic() - start)))
    print("SAVED", len(configs))


if __name__ == "__main__":
    run(*sys.argv[1:])
