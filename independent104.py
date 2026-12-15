"""Offline arithmetic cross-check. No PyTorch, device modules or result hashes."""

import ctypes
import math
import struct

f32 = ctypes.c_float
_libm = ctypes.CDLL("libm.so.6")
_fma = _libm.fmaf
_fma.restype = f32
_fma.argtypes = (f32, f32, f32)
_sqrt = _libm.sqrtf
_sqrt.restype = f32
_sqrt.argtypes = (f32,)


def rn(x):
    return f32(x).value


def encode(x):
    # Arithmetic NaNs on the observed CUDA build use this canonical encoding.
    return b"\xff\xff\xff\x7f" if math.isnan(x) else struct.pack("<f", x)


def coefficients(k, n):
    lr = 0.002 if k == "lr" else 5e-4
    a, b = (0.75, 0.999) if k == "beta" else (0.9, 0.99)
    eps = 1e-8 if k == "eps" else 1e-6
    wd = 0 if k == "wd" else 0.01
    return tuple(
        map(
            rn,
            (
                1 - a,
                1 - b,
                b,
                1 / math.sqrt(1 - b**n),
                eps,
                1 - lr * wd,
                -lr / (1 - a**n),
            ),
        )
    )


def update(old, gradient, coeff):
    if gradient is None:
        return old
    width = len(gradient)
    if width == 0 or width % 4 or len(old) != 3 * width:
        raise ValueError("shape")
    mix, variance, beta, scale, eps, decay, step = coeff
    arrays = [old[i : i + width] for i in range(0, 3 * width, width)] + [gradient]
    banks = [bytearray() for _ in range(3)]
    for w, m, v, g in zip(
        *(struct.unpack(f"<{width // 4}f", a) for a in arrays), strict=True
    ):
        m = _fma(rn(g - m), mix, m)
        v = _fma(rn(g * g), variance, rn(beta * v))
        denom = rn(rn(_sqrt(v) * scale) + eps)
        w = _fma(rn(m / denom), step, rn(decay * w))
        for dest, x in zip(banks, (w, m, v), strict=True):
            dest.extend(encode(x))
    return b"".join(banks)


def trajectory(keys, initial, gradient):
    states = {}
    steps = dict.fromkeys(keys, 0)
    for k in keys:
        first = initial(k)
        states[k] = first + bytes(2 * len(first))
    for n in range(1, 5):
        for k in keys:
            g = gradient(k, n)
            if g is not None:
                steps[k] += 1
                states[k] = update(states[k], g, coefficients(k, steps[k]))
            yield n, k, steps[k], states[k]
