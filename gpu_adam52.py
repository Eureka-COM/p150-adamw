"""Replace only the G3 updater in the frozen series 51 CUDA training driver."""

import ctypes as c
import hashlib
import os
import struct
import sys
import time
from pathlib import Path

import torch
from norm48 import guard, require

import gpu_train51
from adam52 import coefficients, source


def controls(library):
    check = library.compare52
    check.argtypes = [c.c_void_p] * 3 + [c.c_uint, c.c_void_p, c.c_void_p]
    check.restype = c.c_int
    generator = torch.Generator(device="cuda").manual_seed(5201)
    total = 0

    def batch(x, y, z):
        nonlocal total
        values = [a.contiguous() for a in (x, y, z)]
        require(
            all(
                a.is_cuda and a.dtype == torch.int32 and a.shape == x.shape
                for a in values
            ),
            "control dtype",
        )
        require(
            all(bool(((a & 0x7FFFFFFF) < 0x7F800000).all()) for a in values)
            and bool((y & 0x7FFFFFFF).all()),
            "finite operands, nonzero divisor",
        )
        errors = torch.full_like(values[0], -1)
        n = x.numel()
        require(
            check(
                *(a.data_ptr() for a in values),
                n,
                errors.data_ptr(),
                torch.cuda.current_stream().cuda_stream,
            )
            == 0,
            "controls launch",
        )
        if bool(errors.any()):
            i = int(torch.nonzero(errors.flatten())[0, 0])
            raise ValueError(
                (
                    "mac/mul/div/add mask",
                    total,
                    i,
                    int(errors.flatten()[i]),
                    [hex(int(a.flatten()[i]) & 0xFFFFFFFF) for a in values],
                )
            )
        total += n
        time.sleep(0.024)

    pos = [
        0,
        1,
        2,
        0x3FFFFF,
        0x7FFFFE,
        0x7FFFFF,
        0x800000,
        0x800001,
        0x33000000,
        0x33800000,
        0x347FFFFF,
        0x3EFFFFFF,
        0x3F000000,
        0x3F7FFFFF,
        0x3F800000,
        0x3F800001,
        0x40000000,
        0x40400000,
        0x7EFFFFFF,
        0x7F7FFFFF,
    ]
    edge = torch.tensor(
        pos + [i - (1 << 31) for i in pos], device="cuda", dtype=torch.int32
    )
    nonzero = edge[(edge & 0x7FFFFFFF) != 0]
    batch(*torch.meshgrid(edge, nonzero, edge, indexing="ij"))
    print("BOUNDARY", total)
    for i in range(64):
        if i % 16 == 0:
            guard()
        # Uniform finite bit words, with additional cancellation cases.
        xyz = torch.randint(
            0,
            0xFF000000,
            (3, 65536),
            device="cuda",
            dtype=torch.int64,
            generator=generator,
        )
        x, y, z = (
            torch.where(xyz < 0x7F800000, xyz, xyz + 0x800000).to(torch.int32).unbind()
        )
        y = torch.where((y & 0x7FFFFFFF) == 0, 1, y)
        if i % 4 == 1:
            z = x ^ (-2147483648)
        if i % 4 == 2:
            t = -(x.view(torch.float32) * y.view(torch.float32))
            z = torch.where(torch.isfinite(t), t.view(torch.int32), z)
        if i % 4 == 3:
            x, y, z = [(a & (-2147483648 + 0x7FFFFF)) | 0x3F800000 for a in (x, y, z)]
        batch(x, y, z)
        if (i + 1) % 16 == 0:
            print("CHECK", i + 1, total)
    print("CONTROL_PASS", total, total * 4)


class DeviceUpdate:
    def __init__(self, library):
        self.update = library.update52
        self.update.argtypes = [c.c_void_p] * 7 + [
            c.c_uint,
            c.POINTER(c.c_uint32),
            c.c_void_p,
        ]
        self.update.restype = c.c_int
        self.count = 0

    def __call__(self, n, state, g):
        require(n == self.count + 1 and len(state) == 3, "update sequence")
        inputs = (*state, g)
        require(
            all(
                t.is_cuda
                and t.is_contiguous()
                and t.shape == (199976,)
                and t.dtype == torch.float32
                for t in inputs
            ),
            "state layout",
        )
        result = tuple(torch.empty_like(t) for t in state)
        words = coefficients(n)
        require(
            self.update(
                *(t.data_ptr() for t in (*inputs, *result)),
                g.numel(),
                (c.c_uint32 * 7)(*words),
                torch.cuda.current_stream().cuda_stream,
            )
            == 0,
            "update launch",
        )
        self.count = n
        print("INTEGER", n, struct.pack("<7I", *words).hex())
        return result


def run(path):
    require(os.getenv("CUDA_VISIBLE_DEVICES") == "0", "GPU selection")
    guard()
    torch.cuda.set_per_process_memory_fraction(0.10, 0)
    text = Path("shared52.cu").read_bytes()
    require(source().encode() == text, "shared source")
    print("SHARED", hashlib.sha256(text).hexdigest())
    library = c.CDLL(str(Path("libadam52.so").resolve()))
    controls(library)
    candidate = DeviceUpdate(library)
    # The existing driver passes its own gradients and prior states to this callback.
    previous = gpu_train51.advance
    try:
        gpu_train51.advance = candidate
        gpu_train51.run(path, Path("trajectory.bin"))
    finally:
        gpu_train51.advance = previous
    require(candidate.count == 100, "incomplete updates")
    print("INTEGER_PASS", candidate.count)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
