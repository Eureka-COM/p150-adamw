"""Measure logical single-chip API payload for the fixed G3 literal sequence."""

import hashlib
import struct
from collections import Counter

import torch

from audit_fill import locked_trace
from audit_live import HERE, check, raw


def verify_delta(start, end, name=None, size=0):
    expected = start.copy()
    if name:
        expected[name + "_calls"] += 1
        expected[name + "_bytes"] += size
    check(expected == end, ("API payload", expected, end))


def measure(rt, mode, trace, factory):
    check(mode in ("host", "device") and rt.tp == 1, "mode")
    rt.g3_fill = factory(rt, 1, mode)
    base = rt.payload.copy()
    stream = hashlib.sha256()
    for i, row in enumerate(trace, 1):
        label, b, h, r, c, bits, lower = row.split()
        shape = tuple(map(int, (b, h, r, c)))
        x = struct.unpack(">f", bytes.fromhex(bits))[0]
        expected = torch.full(shape, x, dtype=torch.float32)
        if lower == "1":
            expected = expected.tril()
        size = expected.numel() * 4
        from device_fill import literal

        before = rt.payload.copy()
        t = literal(rt, label, shape, x, lower=lower == "1")
        mid = rt.payload.copy()
        verify_delta(before, mid, "rep" if mode == "host" else None, size)
        got = rt.chips(t)
        verify_delta(mid, rt.payload, "read", size)
        check(
            got.dtype == torch.float32
            and got.shape == expected.shape
            and raw(got) == raw(expected),
            (mode, i),
        )
        stream.update(raw(got))
        print(
            "API",
            mode,
            i,
            mid["rep_calls"] - before["rep_calls"],
            mid["rep_bytes"] - before["rep_bytes"],
            rt.payload["read_bytes"] - mid["read_bytes"],
            stream.hexdigest(),
            flush=True,
        )
    rt.g3_fill.finish()
    totals = Counter(rt.payload)
    totals.subtract(base)
    print(
        "TOTAL",
        mode,
        totals["rep_calls"],
        totals["rep_bytes"],
        totals["read_calls"],
        totals["read_bytes"],
        stream.hexdigest(),
        flush=True,
    )
    return stream.digest()


if __name__ == "__main__":
    from live_batch import open_device
    # isort: split
    from device_fill import FillLog

    rows = locked_trace(HERE / "fills44.tsv")
    rt = open_device()
    try:
        check(
            measure(rt, "host", rows, FillLog) == measure(rt, "device", rows, FillLog),
            "stream",
        )
    finally:
        rt.close()
    print("PASS literal payload", len(rows))
