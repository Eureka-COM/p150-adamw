"""Reconstruct both interpolation orders with libm, independent of TT and torch."""

import math
import struct

from independent104 import _fma, _sqrt, encode, rn


def coefficients(name, n):
    a = {
        "beta0": 0,
        "sign0": 0,
        "nonfinite": 0,
        "beta_quarter": 0.25,
        "beta_below": 0.5 - 2**-24,
        "beta_half": 0.5,
        "sign_half": 0.5,
        "beta_above": 0.5 + 2**-24,
        "beta_high": 1 - 2**-18,
    }.get(name, 0.9)
    b = {"beta2_zero": 0.0, "v_long": 0.999}.get(name, 0.99)
    return tuple(
        map(
            rn,
            (
                1 - a,
                1 - b,
                b,
                1 / math.sqrt(1 - b**n),
                0 if name == "eps_zero" else 1e-6,
                1 - 5e-6,
                -0.0005 / (1 - a**n),
            ),
        )
    )


def advance(previous, gradient, name, n, candidate):
    blend, variance, beta, scale, eps, decay, step = coefficients(name, n)
    fields = [bytearray() for _ in range(3)]
    for w, m, v, g in zip(
        *(struct.unpack("<1024f", s) for s in (*previous, gradient)), strict=True
    ):
        delta = rn(g - m)
        if candidate and blend >= 0.5:
            m = _fma(-delta, rn(1 - blend), g)
        else:
            m = _fma(delta, blend, m)
        v = _fma(rn(g * g), variance, rn(v * beta))
        denom = rn(rn(_sqrt(v) * scale) + eps)
        if denom == 0:
            ratio = math.nan if math.isnan(m) or m == 0 else math.copysign(math.inf, m)
        else:
            ratio = rn(m / denom)
        w = _fma(ratio, step, rn(w * decay))
        for buf, value in zip(fields, (w, m, v), strict=True):
            buf.extend(encode(value))
    return tuple(map(bytes, fields))
