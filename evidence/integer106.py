"""Independent binary32 arithmetic. Finite values are integer multiples of 2**-149.

No TT, PyTorch, libm.fmaf, or floating-point arithmetic on the measured states.
Host-side hyperparameter preparation follows the experiment's binary64 convention.
"""

import math
import struct

SIGN = 0x80000000
INF = 0x7F800000
NAN = 0x7FFFFFFF
ONE = 0x3F800000
MAG = 0x7FFFFFFF


def units(x):
    e = (x >> 23) & 255
    m = x & 0x7FFFFF
    n = ((1 << 23) + m) << (e - 1) if e else m
    return -n if x & SIGN else n


def pack(q, shift):
    return min(INF, (shift << 23) + q)


def round_ratio(num, den):
    """Magnitude in units of the smallest subnormal. Round ties to even."""
    e = num.bit_length() - den.bit_length()
    if e > 23 and num < den << e:
        e -= 1
    shift = max(0, e - 23)
    scaled = den << shift
    q, r = divmod(num, scaled)
    q += 2 * r > scaled or (2 * r == scaled and q & 1)
    return pack(q, shift)


def fma(x, y, z):
    a, b, c = x & MAG, y & MAG, z & MAG
    s = (x ^ y) & SIGN
    if max(a, b, c) > INF:
        return NAN
    if a == INF or b == INF:
        if not a or not b or (c == INF and s != z & SIGN):
            return NAN
        return s | INF
    if c == INF:
        return z
    exact = units(x) * units(y) + (units(z) << 149)
    if not exact:
        return s & z if not c else 0
    return (SIGN if exact < 0 else 0) | round_ratio(abs(exact), 1 << 149)


def mul(x, y):
    return fma(x, y, (x ^ y) & SIGN)


def div(x, y):
    a, b = x & MAG, y & MAG
    s = (x ^ y) & SIGN
    if max(a, b) > INF or a == b == INF or a == b == 0:
        return NAN
    if a == INF or not b:
        return s | INF
    if b == INF:
        return s
    return s | round_ratio(units(a) << 149, units(b))


def sqrt(x):
    if x in (INF, 0, SIGN):
        return x
    if x > INF:
        return NAN
    radicand = units(x) << 149
    root = math.isqrt(radicand)
    shift = max(0, root.bit_length() - 24)
    q = root >> shift
    mid = ((2 * q + 1) ** 2) << (2 * shift)
    q += 4 * radicand > mid or (4 * radicand == mid and q & 1)
    return pack(q, shift)


def step_f32(n):
    """Convert a step value to binary32 (matching PyTorch float32 state['step'])."""
    return struct.unpack("<f", struct.pack("<f", float(n)))[0]


def next_step(step):
    """Advance a binary32 step counter by 1.0f (saturates at 2**24)."""
    return step_f32(step_f32(step) + 1.0)


def constants(a, b, n, lr=5e-4, eps=1e-6, wd=0.01, mode="single"):
    if mode not in ("single", "foreach"):
        raise ValueError(f"unsupported mode: {mode}")

    def bits(v):
        return struct.unpack("<I", struct.pack("<f", v))[0]

    t = step_f32(n)
    mix = bits(1 - a)
    complement = fma(mix ^ SIGN, ONE, ONE)
    bc2_sqrt = (1 - b**t) ** 0.5
    scale = bits(bc2_sqrt) if mode == "foreach" else bits(1.0 / bc2_sqrt)
    return (
        mix,
        complement,
        bits(1 - b),
        bits(b),
        scale,
        bits(eps),
        bits(1 - wd * lr),
        bits(-lr / (1 - a**t)),
    )


def step(w, m, v, g, cfg, variant, mode="single"):
    mix, other, var, b, scale, eps, decay, lr = cfg
    diff = fma(g, ONE, m ^ SIGN)
    if variant and mix >= 0x3F000000:
        m = fma(diff ^ SIGN, other, g)
    else:
        m = fma(diff, mix, m)
    v = fma(mul(g, g), var, mul(v, b))
    root = sqrt(v)
    scaled = div(root, scale) if mode == "foreach" else mul(root, scale)
    denom = fma(scaled, ONE, eps)
    w = fma(div(m, denom), lr, mul(w, decay))
    return w, m, v


def advance(state, grad, config, variant=True, mode="single"):
    length = len(grad)
    if not length or length % 4 or len(state) != 3 * length:
        raise ValueError("shape")
    outputs = [bytearray() for _ in range(3)]
    arrays = [state[i : i + length] for i in range(0, 3 * length, length)] + [grad]
    for inputs in zip(
        *(struct.unpack(f"<{length // 4}I", x) for x in arrays), strict=True
    ):
        for dest, value in zip(
            outputs, step(*inputs, config, variant, mode=mode), strict=True
        ):
            dest.extend(value.to_bytes(4, "little"))
    return b"".join(outputs)
