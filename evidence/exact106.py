"""Recompute signed binary32 states using the separate integer arithmetic engine."""

import struct
from collections import Counter
from pathlib import Path

from snapshot67 import require, sha

import boundary105
import challenge106
import integer106 as arithmetic

SEED = 211853908564901833022619119318472744556
OLD_SEED = 318208302371261211398322984564025311490
BITS = "<1024I"
SIZES = 3072 * 4
OLD_BETAS = {
    "beta0": 0.0,
    "sign0": 0.0,
    "nonfinite": 0.0,
    "beta_quarter": 0.25,
    "beta_below": 0.5 - 2**-24,
    "beta_half": 0.5,
    "sign_half": 0.5,
    "beta_above": 0.5 + 2**-24,
    "beta_high": 1 - 2**-18,
}
BETAS = (
    0.0,
    2**-26,
    0.125,
    0.35,
    0.5 - 2**-25,
    0.5,
    0.5 + 2**-26,
    0.5 + 2**-25,
    0.65,
    0.9,
    1 - 2**-20,
)


def params(key, previous):
    family = k = key[2:] if previous else key.split("_")[0]
    a = OLD_BETAS.get(k, 0.9) if previous else BETAS[int(key.split("_")[1])]
    b = 0 if k == "beta2_zero" else (0.999 if family in ("small", "v_long") else 0.99)
    return a, b, 1e-6 if family != "eps_zero" else 0.0


def expected_special(k, n, i, j, grad):
    if n < 2 or not k.startswith("special_") or i % 4 == 0:
        return None
    if i % 4 == 1:
        return arithmetic.NAN
    if i % 4 == 3:
        return arithmetic.INF if j == 2 else None
    if j == 2:
        return arithmetic.INF
    if j == 1 and n == 2 and int(k.split("_")[1]) >= 7:
        return grad
    return arithmetic.NAN


def verify_slice(key, n, index, values, injection):
    counter = Counter()
    for i, x in enumerate(values):
        want = expected_special(key, n, i, index, injection[i])
        if want is not None:
            require(want == x, (key, n, index, i, hex(x), hex(want)))
            counter[x] += 1
        elif x & arithmetic.MAG >= arithmetic.INF:
            raise ValueError((key, n, index, i, "unexpected nonfinite"))
    return counter


def compare(gpu, sim, previous=False):
    module, seed = (boundary105, OLD_SEED) if previous else (challenge106, SEED)
    keys = module.LABELS
    raw = [
        p.read_bytes()
        for p in (gpu / "states.bin", sim / "old.bin", sim / "candidate.bin")
    ]
    require(all(len(b) == 4 * len(keys) * SIZES for b in raw), "length")
    require(raw[0] == raw[2], "CUDA differs from candidate")
    pos = 0
    totals = Counter()
    failed = set()
    exc = Counter()
    bits = 0
    signatures = set()
    setups = set()
    samples = {}
    for k in keys:
        initial = b"".join(module.vector(seed, k, 0))
        inputs = initial + b"".join(module.vector(seed, k, n) for n in range(1, 5))
        signatures.add(sha(inputs))
        setups.add((sha(inputs), params(k, previous)))
        samples[k] = (initial, initial)
    rows = [
        "key\tstep\tfield\twords\told_diff\tzero_sign_only\tmix_bits\told_sha256\tshared_sha256"
    ]
    for n in range(1, 5):
        for k in keys:
            grad = module.vector(seed, k, n)
            a, b, eps = params(k, previous)
            config = arithmetic.constants(a, b, n, eps=eps)
            before, updated = samples[k]
            before = arithmetic.advance(before, grad, config, False)
            updated = arithmetic.advance(updated, grad, config, True)
            require(
                before == raw[1][pos : pos + SIZES]
                and updated == raw[0][pos : pos + SIZES],
                (k, n, "arithmetic"),
            )
            samples[k] = before, updated
            injection = struct.unpack(BITS, module.vector(seed, k, 2))
            for j, f in enumerate("wmv"):
                part = slice(j * 4096, (j + 1) * 4096)
                old, standard = before[part], updated[part]
                xs, ys = struct.unpack(BITS, old), struct.unpack(BITS, standard)
                if not previous:
                    exc.update(verify_slice(k, n, j, ys, injection))
                diffs = [(x, y) for x, y in zip(xs, ys, strict=True) if x != y]
                bits += sum((x ^ y).bit_count() for x, y in diffs)
                signed = sum({x, y} == {0, arithmetic.SIGN} for x, y in diffs)
                if diffs:
                    failed.add(k)
                totals[f] += len(diffs)
                totals["signed"] += signed
                rows.append(
                    f"{k}\t{n}\t{f}\t1024\t{len(diffs)}\t{signed}\t{config[0]:08x}\t{sha(old)}\t{sha(standard)}"
                )
            pos += SIZES
    require(pos == len(raw[0]), "offsets")
    print(
        "SERIES",
        105 if previous else 106,
        "INPUTS",
        len(signatures),
        "SETUPS",
        len(setups),
        "CASES",
        len(keys),
    )
    print(
        "OLD",
        "passed",
        len(keys) - len(failed),
        "diff w m v",
        *(totals[x] for x in "wmv"),
        "sign",
        totals["signed"],
        "bits",
        bits,
    )
    if previous:
        require(
            len(setups) == 29 and len(signatures) == 27 and bits == 95106,
            "negative control",
        )
    else:
        require(
            exc[arithmetic.NAN] == 41216 and sum(exc.values()) == 59136,
            "exception coverage",
        )
        print("EXCEPTIONS", {hex(k): v for k, v in sorted(exc.items())})
    print("INTEGER_MATCH", pos // 4, "per writer", "CANDIDATE", sha(raw[0]))
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    import sys

    for p in map(Path, sys.argv[1:]):
        (gpu,) = p.glob("*-gpu-*")
        (sim,) = p.glob("*-simulate-*")
        compare(gpu / "gpu", sim / "simulate", gpu.name.startswith("boundary105-"))
