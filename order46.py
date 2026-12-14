"""Reconcile a few saved RTX 5090 AdamW states. No model or optimizer execution."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load

N = 199976
PADDED = 200704
MANIFEST = "7151b68e0cc5bc1fb2f76ada03a7a6668895e2611b7df6aa2cdf5b93f79653b7"
TT = "18fa9de33261db6f9ebada83d337895189593db68884ff2ebebd6f4e03d2896e"
H = "e20e2d5f9757efb922c825f790a7cd13743f07a055b8f4ca780b06525dabcde1"
F = np.float32
KEYS = ("w", "m", "v")


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"archive changed: {path}")
    return data


def valid(x, shape):
    if x.dtype != F or x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"invalid array: {x.dtype} {x.shape} expected {shape}")
    return x


def archive(logs):
    folder = logs / "g345-5090-222419"
    hashes = checked(folder / "SHA256SUMS", MANIFEST).decode().splitlines()
    pins = {name: digest for digest, name in (line.split() for line in hashes)}
    if len(pins) != len(hashes) or len(pins) != 105:
        raise ValueError("manifest")

    def fetch(name):
        return checked(folder / name, pins[name])

    initial = load(fetch("inputs.safetensors"))
    layout = json.loads(fetch("layout.json"))
    if len(layout) != 21 or len({k for k, _ in layout}) != 21:
        raise ValueError("parameter order")
    w = np.concatenate(
        [valid(initial["state." + k], tuple(shape)).ravel() for k, shape in layout]
    )
    valid(w, (N,))
    saved = load(checked(logs / "g344-device-215632/step1/result.safetensors", TT))
    tt = {}
    for key in (*KEYS, "g"):
        x = valid(saved[key], (PADDED,))
        if x[N:].view("u4").any():
            raise ValueError("padding " + key)
        tt[key] = x[:N]
    cuda = {}
    for name in ("same_gradient", "step1", "step2", "step99", "step100"):
        row = load(fetch(name + ".safetensors"))
        for key in KEYS if name == "same_gradient" else (*KEYS, "g"):
            valid(row[key], (N,))
        cuda[name] = row
    return initial, w, tt, cuda


def compare(label, x, y, expected=0):
    valid(x, y.shape)
    valid(y, y.shape)
    u, v = x.ravel().view("u4"), y.ravel().view("u4")
    bad = np.flatnonzero(u != v)
    first = "-"
    if bad.size:
        i = bad[0]
        first = f"{i}:{u[i]:08x}/{v[i]:08x}"
    print(label, u.size - bad.size, u.size, first, flush=True)
    if expected is not None and bad.size != expected:
        raise ValueError(label)
    return bad.size


def order(n, state, g, scalar, fma, sqrt, divide):
    """The candidate has no access to the expected outputs."""
    w, m, v = state
    next_m = fma(g - m, scalar(0.1), m)
    next_v = fma(g * g, scalar(0.01), v * scalar(0.99))
    scale = scalar(1.0 / (1.0 - 0.99**n) ** 0.5)
    denom = sqrt(next_v) * scale + scalar(1e-6)
    decayed = w * scalar(1.0 - 5e-4 * 0.01)
    next_w = fma(divide(next_m, denom), scalar(-5e-4 / (1.0 - 0.9**n)), decayed)
    return next_w, next_m, next_v


def cases(w, tt, cuda):
    start = (w, np.zeros_like(w), np.zeros_like(w))
    yield "same", start, [(1, tt["g"], cuda["same_gradient"])]
    yield (
        "native",
        start,
        [(n, cuda[f"step{n}"]["g"], cuda[f"step{n}"]) for n in (1, 2)],
    )
    yield (
        "late",
        tuple(cuda["step99"][k] for k in KEYS),
        [(100, cuda["step100"]["g"], cuda["step100"])],
    )


def normalization(data, h):
    x = valid(data["x"], (1, 64, 128))
    w = valid(data["state.attention_norm.weight"], (128,))
    # p150-pytorch/norm_default.py, widths 32, 8, 1 in left-to-right order.
    t = x * x
    for width in (32, 8, 1):
        blocks = np.split(t, t.shape[-1] // width, axis=-1)
        t = blocks[0]
        for block in blocks[1:]:
            t = t + block
    arg = t * F(1 / 128) + F(1e-5)
    inv = F(1) / np.sqrt(arg)
    result = (x * inv) * w
    if hashlib.sha256(result.tobytes()).hexdigest() != H:
        raise ValueError("different from recorded TT normalization")
    print("TT_NORM_SHA256", H)
    compare("TT_NORM_vs_5090", result, h, 3094)
    print(
        "TT_NORM_ROWS_DIFFER",
        np.any(result.view("u4") != h.view("u4"), axis=-1).sum(),
        64,
    )
    # Recover the unique common FP32 multiplier *only* as a diagnostic.
    # For fixed nonzero x the rounded product is monotone in that multiplier.
    if np.any(w != 1) or np.any(x == 0):
        raise ValueError("unit weights and nonzero inputs required")
    inferred = np.median(h.astype("f8") / x, axis=-1, keepdims=True).astype(F)
    if not np.array_equal((x * inferred).view("u4"), h.view("u4")):
        raise ValueError("inconsistent row scales")
    for side in (-np.inf, np.inf):
        neighbour = np.nextafter(inferred, F(side))
        if np.any(np.all((x * neighbour).view("u4") == h.view("u4"), axis=-1)):
            raise ValueError("ambiguous scale")
    if not (np.all(inv > 0) and np.all(inferred > 0)):
        raise ValueError("expected positive scales")
    delta = inferred.view("u4").astype("i8") - inv.view("u4")
    print(
        "INFERRED_SCALE_ULP_5090_MINUS_TT",
        *(f"{d}:{np.sum(delta == d)}" for d in np.unique(delta)),
    )
    alternative = (x * (1 / np.sqrt(arg.astype(np.float64))).astype(F)) * w
    compare("DIAGNOSTIC_inverse_sqrt64", alternative, h, None)


def reconcile(logs):
    data, w, tt, cuda = archive(logs)
    normalization(data, cuda["step1"]["h"])
    for k, miss in zip(KEYS, (4941, 0, 70796), strict=True):
        compare("TT_vs_same_" + k, tt[k], cuda["same_gradient"][k], miss)
    compare("TT_scale_first", tt["g"] * F(0.01) * tt["g"], tt["v"])

    # One correctly rounded binary32 multiply-add, including cancellation.
    fmaf = ctypes.CDLL("libm.so.6").fmaf
    fmaf.argtypes = [ctypes.c_float] * 3
    fmaf.restype = ctypes.c_float

    def mac(a, b, c):
        return np.fromiter(
            (fmaf(x, float(b), y) for x, y in zip(a, c, strict=True)), dtype=F, count=N
        )

    def negative(label, value, baseline):
        if not compare(label, value, baseline, None):
            raise ValueError("unresolved negative control " + label)

    for name, state, steps in cases(w, tt, cuda):
        for n, g, ref in steps:
            label = f"{name}.{n}."
            old = state
            state = order(n, old, g, F, mac, np.sqrt, np.divide)
            for k, value in zip(KEYS, state, strict=True):
                compare(label + k, value, ref[k])
            # Negative controls change one operation at a time.
            weight, m, v = state
            separate = g * g * F(0.01) + old[2] * F(0.99)
            if n > 1:
                negative(label + "separate_v", separate, v)
            root = np.sqrt(v)
            scaled = root * F(1 / (1 - 0.99**n) ** 0.5)
            denom = scaled + F(1e-6)
            decay = old[0] * F(1 - 5e-4 * 0.01)
            step = F(-5e-4 / (1 - 0.9**n))
            negative(label + "separate_w", decay + (m / denom) * step, weight)
            divided = root / F((1 - 0.99**n) ** 0.5) + F(1e-6)
            negative(
                label + "divide_by_bias_root",
                mac(m / divided, step, decay),
                weight,
            )
    print("PASS archived AdamW arithmetic only", 4, 3 * N)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    reconcile(parser.parse_args().logs)
