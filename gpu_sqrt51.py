"""CUDA verification of the same integer square root used by the BRISC kernel."""

import ctypes as c
import hashlib
import os
import sys
import time
from pathlib import Path

import torch
from edge_refine import refined_mac
from fp32_refine import quotient, root
from gpu_rsq49 import exact
from norm48 import bits, guard, require

from order46 import N, order

PIN = "4ad724e3bac6a58ad1adb3112d0314402ffcd7cc9b3847b3939253050471c41d"


def device_root():
    f = c.CDLL(str(Path("sqrt51.so").resolve())).launch
    f.argtypes = [c.c_void_p, c.c_void_p, c.c_uint, c.c_void_p]
    f.restype = c.c_int

    def launch(x):
        require(
            x.is_cuda
            and x.dtype == torch.float32
            and x.is_contiguous()
            and 0 < x.numel() <= 1048576,
            "input",
        )
        y = torch.empty_like(x)
        require(
            f(
                x.data_ptr(),
                y.data_ptr(),
                x.numel(),
                torch.cuda.current_stream().cuda_stream,
            )
            == 0,
            "kernel",
        )
        return y

    return launch


def pause(t):
    torch.cuda.synchronize()
    time.sleep(max(0.007, 5 * (time.monotonic() - t)))


def sweep(sqrt):
    count = 0
    negzero = torch.tensor([-0.0], device="cuda")
    exact("negative zero", sqrt(negzero), negzero)
    for exponent in range(255):
        if exponent % 32 == 0:
            guard()
        lo, hi = exponent << 23, (exponent + 1) << 23
        for start in range(lo, hi, 1 << 20):
            t = time.monotonic()
            stop = start + (1 << 20)
            x = torch.arange(start, stop, device="cuda", dtype=torch.int32).view(
                torch.float32
            )
            require(int(bits(x)[0]) == start and int(bits(x)[-1]) == stop - 1, "range")
            count += exact(hex(start), sqrt(x), torch.sqrt(x))
            pause(t)
        require(count == hi, "domain")
        print("RANGE", hex(lo), hex(hi), count)


def replay(path, sqrt):
    blob = bytearray(path.read_bytes())
    require(hashlib.sha256(blob).hexdigest() == PIN, "gradient archive")
    data = torch.frombuffer(blob, dtype=torch.float32).view(101, N)
    w = data[0].cuda()
    state = w, torch.zeros_like(w), torch.zeros_like(w)
    for n in range(1, 101):
        if n % 20 == 1:
            guard()
        t = time.monotonic()
        g = data[n].cuda()

        def checked(x, n=n):
            actual = sqrt(x)
            exact("second moment", actual, torch.sqrt(x))
            old = torch.where(x == 0, x, root(torch, torch.where(x == 0, 1.0, x)))
            diff = (bits(old) != bits(actual)).nonzero().flatten()
            require(diff.numel() < 10, "excess mismatches")
            for i in diff.tolist():
                scale = 1.0 / (1.0 - 0.99**n) ** 0.5
                print(
                    "ROOT",
                    n,
                    i,
                    *(
                        f"{int(bits(v)[i]) & 0xFFFFFFFF:08x}"
                        for v in (
                            x,
                            old,
                            actual,
                            old * scale + 1e-6,
                            actual * scale + 1e-6,
                        )
                    ),
                )
            return actual

        state = order(
            n,
            state,
            g,
            lambda k, g=g: torch.full_like(g, k),
            lambda a, b, c: refined_mac(torch, a, b, c),
            checked,
            lambda a, b: quotient(torch, a, b),
        )
        require(all(bool(torch.isfinite(x).all()) for x in state), "finite")
        print(
            "STATE",
            n,
            *(
                hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
                for x in (g, *state)
            ),
        )
        pause(t)


if __name__ == "__main__":
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "device")
    guard()
    torch.cuda.set_per_process_memory_fraction(0.10, 0)
    print(
        "RUNTIME", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)
    )
    sqrt = device_root()
    replay(Path(sys.argv[1]), sqrt)
    sweep(sqrt)
    guard()
    print("DONE", PIN, torch.cuda.max_memory_allocated())
