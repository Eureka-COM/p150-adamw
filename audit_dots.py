"""Recompute the failing positions and neighbour controls with the host libm fmaf."""

import argparse
import ctypes
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_linked import record
from audit_live import HERE, check, digest, filtered, same, sha

SIZES = {
    "down": 8192,
    "dact": 16384,
    "dw2": 32768,
    "dw1": 32768,
    "dw3": 32768,
    "left": 8192,
    "right": 8192,
}


def fma_pair(x, y):
    func = ctypes.CDLL("libm.so.6").fmaf
    func.argtypes = [ctypes.c_float] * 3
    func.restype = ctypes.c_float

    def total(a, b):
        acc = 0.0
        for u, v in zip(a.tolist(), b.tolist(), strict=True):
            acc = func(u, v, acc)
        return torch.tensor(acc, dtype=torch.float32)

    return sum(total(a, b) for a, b in zip(x.split(128), y.split(128), strict=True))


def audit(logs):
    pinned = filtered((HERE / "series16.log").read_text().splitlines(), "MATCH ")[:100]
    bad = []
    for role in ("screen", "refined"):
        lines, _ = record(logs, role)
        check(filtered(lines, "MATCH ") == pinned, "trace")
        rows = filtered(lines, "SCREEN ")
        check("DONE CPU SCREEN" in lines and len(rows) == 700, role)
        for i, row in enumerate(rows):
            _, num, op, hits, count, *suffix = row.split()
            name = list(SIZES)[i % 7]
            check((int(num), op, int(count)) == (i // 7 + 1, name, SIZES[name]), row)
            if hits != count:
                check(
                    role == "screen"
                    and int(hits) + 1 == int(count)
                    and len(suffix) == 4
                    and suffix[2] == "vs",
                    row,
                )
                bad.append((num, op, suffix[0], suffix[1], suffix[3]))
            else:
                check(suffix == ["-"], row)
    lines, path = record(logs, "dots")
    check(
        filtered(lines, "MATCH ") == pinned and "DONE COUNTER" in lines,
        "counterexample trajectory",
    )
    pos = filtered(lines, "POSITION ")
    check(
        len(bad) == len(pos) == 12
        and [l.split()[1:4] for l in pos] == [list(row[:3]) for row in bad],
        "locations",
    )
    file = path / "dots.safetensors"
    check("FILE dots.safetensors " + sha(file) in lines, "hash")
    d = load_file(file)
    for k, n in ((64, 2), (128, 1), (256, 9)):
        a, b, old, new, ref = [
            d[x + str(k)] for x in ("a", "b", "before", "after", "ref")
        ]
        check(a.shape == b.shape == (2 * n, k) and ref.shape == (2 * n,), "samples")
        check(f"PAIRS {k} {2 * n} " + digest(a, b) in lines, "operands")
        gold = torch.stack([fma_pair(x, y) for x, y in zip(a, b, strict=True)])
        same(new, gold, "fmaf")
        same(ref, gold, "WSL")
        same(old[1::2], gold[1::2], "neighbours")
        check(
            (old[::2].view(torch.int32) != gold[::2].view(torch.int32)).all(),
            "missing negative",
        )
        subset = [
            row
            for row in bad
            if (64 if row[1].startswith("dw") else 128 if row[1] == "dact" else 256)
            == k
        ]
        for i, row in enumerate(subset):
            for word, expected in ((old[2 * i], row[3]), (new[2 * i], row[4])):
                check(
                    f"{word.view(torch.int32).item() & 0xFFFFFFFF:08x}" == expected,
                    "screen bits",
                )
        print("FMA", k, n, "repairs", n, "controls")
    print(
        "PASS",
        sum(SIZES.values()) * 100,
        "WSL CPU words, 12 device repairs and 12 controls",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", type=Path)
    audit(ap.parse_args().logs)
