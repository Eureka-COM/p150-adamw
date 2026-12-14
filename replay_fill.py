"""Read every FP32 page, including padding, from a standalone G3 literal replay."""

import hashlib
import struct

import torch

from audit_fill import locked_trace
from audit_live import HERE, check, raw
from live_batch import open_device

# isort: split
from device_fill import generate


def replay(rt):
    trace = locked_trace(HERE / "fills44.tsv")
    stream = hashlib.sha256()
    total = logical = 0
    for i, row in enumerate(trace, 1):
        name, b, h, r, c, bits, lower = row.split()
        shape = tuple(map(int, (b, h, r, c)))
        v = struct.unpack(">f", bytes.fromhex(bits))[0]
        t = generate(rt, shape, v, lower == "1")
        view = t.reshape(t.padded_shape)
        check(view.buffer_address() == t.buffer_address(), "non-alias")
        actual = rt.chips(view)
        value = torch.full(shape, v, dtype=torch.float32)
        if lower == "1":
            value = value.tril()
        expected = torch.nn.functional.pad(
            value, (0, -shape[3] % 32, 0, -shape[2] % 32)
        )
        check(
            actual.dtype == torch.float32
            and torch.equal(actual.view(torch.int32), expected.view(torch.int32)),
            (i, name),
        )
        stream.update(raw(actual))
        logical += value.numel()
        total += actual.numel()
        if i % 32 == 0 or i == len(trace):
            print("PAGES", i, logical, total, stream.hexdigest(), flush=True)
    print("PASS PAGES", len(trace), logical, total - logical, flush=True)


if __name__ == "__main__":
    runtime = open_device()
    try:
        replay(runtime)
    finally:
        runtime.close()
