"""Standalone deterministic input generator for Round 108 (36 edge cases x 12 updates).

Needs only Python 3.10+ (standard library). Covers PyTorch default hyperparameters,
extreme scales, subnormals, huge values, NaN/Inf states, negative v, cancellation,
signed zeros, and crossing the FP32 step saturation boundary at 2**24.
"""

import hashlib
import struct

SEED = 198352902024766231717758049466029669890
UNSEEN_SEED = 92760224154334002928700236757381937201
STEPS = 12
SIZE = 1024
SIGN = 0x80000000
F32_MAX = 0x7F7FFFFF
T24 = 2**24
STD = (1e-3, 0.9, 0.999, 1e-8, 0.01)

# name: (lr, beta1, beta2, eps, weight_decay, start_step, family)
CASES = {
    "torch_default": (*STD, 0, "dense"),
    "torch_default_wide": (*STD, 0, "wide"),
    "lr1": (1.0, 0.9, 0.999, 1e-8, 0.01, 0, "dense"),
    "lr10_negdecay": (10.0, 0.9, 0.999, 1e-8, 0.5, 0, "dense"),
    "lr_tiny": (1e-8, 0.9, 0.999, 1e-8, 0.01, 0, "dense"),
    "wd0": (1e-3, 0.9, 0.999, 1e-8, 0.0, 0, "dense"),
    "decay_zero": (0.01, 0.9, 0.999, 1e-8, 100.0, 0, "dense"),
    "eps0": (1e-3, 0.9, 0.999, 0.0, 0.01, 0, "dense"),
    "eps0_zero_grad": (1e-3, 0.9, 0.999, 0.0, 0.01, 0, "zero"),
    "eps1": (1e-3, 0.9, 0.999, 1.0, 0.01, 0, "dense"),
    "eps_subnormal": (1e-3, 0.9, 0.999, 1e-45, 0.01, 0, "sub"),
    "b2_near1": (1e-3, 0.9, 1 - 2**-24, 1e-8, 0.01, 0, "dense"),
    "b2_zero": (1e-3, 0.9, 0.0, 1e-8, 0.01, 0, "dense"),
    "b1_near1": (1e-3, 1 - 2**-24, 0.999, 1e-8, 0.01, 0, "dense"),
    "b1_099_b2_05": (1e-3, 0.99, 0.5, 1e-8, 0.01, 0, "dense"),
    "odd_betas": (3e-4, 0.3141592653589793, 0.2718281828459045, 1e-7, 0.05, 0, "dense"),
    "b1_half_b2_zero": (1e-3, 0.5, 0.0, 1e-8, 0.01, 0, "wide"),
    "start99": (*STD, 99, "dense"),
    "start9999": (*STD, 9999, "dense"),
    "start_big_b2near1": (1e-3, 0.9, 1 - 2**-24, 1e-8, 0.01, 1_000_000, "dense"),
    "cross_2p24": (1e-3, 0.9, 1 - 2**-24, 1e-8, 0.01, T24 - 6, "dense"),
    "wide_bits": (*STD, 0, "wide"),
    "wide_bits_b0": (1e-3, 0.0, 0.999, 1e-8, 0.01, 0, "wide"),
    "subnormal": (*STD, 0, "sub"),
    "subnormal_b0": (1e-3, 0.0, 0.99, 1e-8, 0.01, 0, "sub"),
    "huge": (*STD, 0, "huge"),
    "huge_b2zero": (1e-3, 0.9, 0.0, 1e-8, 0.01, 0, "huge"),
    "nan_state": (*STD, 0, "nanstate"),
    "nan_state_b0": (1e-3, 0.0, 0.999, 1e-8, 0.01, 0, "nanstate"),
    "neg_v": (*STD, 0, "negv"),
    "cancel": (*STD, 0, "cancel"),
    "cancel_b_half": (1e-3, 0.5, 0.5, 1e-8, 0.01, 0, "cancel"),
    "zero_grads": (*STD, 0, "zero"),
    "signed_zeros": (*STD, 0, "zeros"),
    "signed_zeros_b0": (1e-3, 0.0, 0.0, 0.0, 0.0, 0, "zeros"),
    "lr10_wide": (10.0, 0.9, 0.999, 1e-8, 0.5, 0, "wide"),
}
LABELS = tuple(CASES)


def finite(u, lo, span):
    return (u & 0x807FFFFF) | ((lo + ((u >> 23) % span)) << 23)


def any_finite(u):
    return u if (u & 0x7F800000) != 0x7F800000 else u & 0x807FFFFF


def vector(seed, key, n):
    fam = CASES[key][6]
    code = hashlib.shake_256(f"nasty:{seed}:{key}:{n}".encode()).digest(12288)
    rows = []
    for i, (a, b, c) in enumerate(struct.iter_unpack("<3I", code)):
        if n == 0:
            if fam == "wide":
                rows.append((any_finite(a), any_finite(b), any_finite(c) & 0x7FFFFFFF))
            elif fam == "sub":
                rows.append((a & 0x807FFFFF, b & 0x807FFFFF, c & 0x007FFFFF))
            elif fam == "huge":
                rows.append((finite(a, 240, 14), finite(b, 230, 24), finite(c, 240, 14) & 0x7FFFFFFF))
            elif fam == "nanstate":
                k = i % 6
                w = [0x7FC00000 | (a & 0x3FFFFF), a & 0x7F800000 | 0x7F800000, finite(a, 115, 14)][k % 3] | (a & SIGN)
                m = [finite(b, 90, 39), 0x7F800001 | (b & 0x3FFFFF), 0xFF800000][k % 3]
                v = [finite(c, 77, 45) & 0x7FFFFFFF, 0x7F800000, 0x7FC00000 | (c & 0xFFFF)][k // 2 % 3]
                rows.append((w, m, v))
            elif fam == "negv":
                rows.append((finite(a, 115, 14), finite(b, 90, 39), finite(c, 77, 45) | (SIGN if i % 3 == 0 else 0) if i % 5 else SIGN))
            elif fam == "zeros":
                rows.append(((i & 1) * SIGN, ((i >> 1) & 1) * SIGN, ((i >> 2) & 1) * SIGN if i % 7 == 0 else 0))
            else:
                rows.append((finite(a, 115, 14), finite(b, 90, 39), finite(c, 77, 45) & 0x7FFFFFFF))
            continue
        if fam == "wide":
            g = any_finite(a)
        elif fam == "sub":
            g = a & 0x807FFFFF
        elif fam == "huge":
            g = finite(a, 200, 54) if n % 3 else (a & SIGN) | F32_MAX
        elif fam == "nanstate":
            g = finite(a, 100, 30) if i % 4 else (a & SIGN) | 0x7FC00000 | (a & 0x3FFFFF)
        elif fam == "zero":
            g = a & SIGN
        elif fam == "zeros":
            g = ((i >> (n % 5)) & 1) * SIGN
        elif fam == "cancel":
            base = finite(b, 100, 30)
            g = base ^ (SIGN if n % 2 else 0)
        else:
            g = finite(a, (110, 45, 115, 60, 127, 90)[n % 6], 25)
        rows.append(g)
    if n == 0:
        return tuple(struct.pack("<1024I", *v) for v in zip(*rows, strict=True))
    return struct.pack("<1024I", *rows)
