"""Reconstruct the literal API meter transcript without TT or torch."""

import hashlib
import struct
import sys
from pathlib import Path

PIN = "5321b78454bdcffd4290ac6ee30f0cf90e3349a653e2ccde92ef78941bccd0f1"
ENV = "PASS environment 1chip {'torch': '2.11.0+cpu', 'safetensors': '0.8.0'}"


def expected(path):
    trace = path.read_bytes()
    if hashlib.sha256(trace).hexdigest() != PIN:
        raise ValueError("trace")
    rows = trace.decode("ascii").splitlines()
    out = [ENV, "TARGET 1chip [0]"]
    for mode, calls in (("host", 1), ("device", 0)):
        stream = hashlib.sha256()
        total = 0
        for i, row in enumerate(rows, 1):
            _, b, h, r, c, bits, tri = row.split()
            b, h, r, c = map(int, (b, h, r, c))
            cell = struct.pack("<I", int(bits, 16))
            image = bytearray()
            for y in range(r):
                width = min(y + 1, c) if tri == "1" else c
                image.extend(cell * width + bytes((c - width) * 4))
            payload = image * (b * h)
            stream.update(payload)
            size = len(payload)
            total += size
            out.extend(
                (
                    f"FILL 1 {i} {row}",
                    f"API {mode} {i} {calls} {calls * size} {size} {stream.hexdigest()}",
                )
            )
        out.extend(
            (
                f"FILLED 1 {mode} {len(rows)} {total // 4}",
                f"TOTAL {mode} {len(rows) * calls} {total * calls} {len(rows)} {total} {stream.hexdigest()}",
            )
        )
    return [*out, f"PASS literal payload {len(rows)}", "EXIT 0"]


def audit(lines, ref):
    if (
        not lines
        or lines[-1] != "EXIT 0"
        or any(
            x in s
            for s in lines
            for x in ("Traceback (", "TT_FATAL", "[tt-metal] signal", " ERROR:")
        )
    ):
        raise ValueError("execution")
    actual = [
        s
        for s in lines
        if s.lstrip().startswith(("TARGET", "FILL", "API", "TOTAL", "EXIT", "PASS"))
    ]
    if ref != actual:
        raise ValueError("transcript")
    return [s for s in actual if s.startswith(("TOTAL ", "PASS literal"))]


if __name__ == "__main__":
    ref = expected(Path(__file__).with_name("fills44.tsv"))
    print(*audit(Path(sys.argv[1]).read_text().splitlines(), ref), sep="\n")
