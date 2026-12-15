"""Audit the independent fill probe and compare one-chip host/TT literal traces."""

import argparse
import hashlib
import math
import struct
from collections import Counter
from pathlib import Path

from audit_live import check


def probe_sequence():
    """Construct bytes from IEEE-754 words, independently of the TT and torch code."""
    expected = []
    sizes = (
        (1, 1, 64, 544),
        (1, 4, 64, 1),
        (1, 8, 1, 3),
        (1, 16, 32, 32),
        (1, 8, 31, 32),
        (2, 2, 33, 65),
        (1, 1, 17, 15),
        (1, 1, 1, 1),
    )
    words = (0, 0x80000000, 0x3F800000, 0xB5BFBE8E, 1, 0x7F7FFFFF, 0x3F800000)
    size = pad = 0
    for b, h, r, c in sizes:
        for k, word in enumerate(words):
            cell = struct.pack("<I", word)
            real, full = [], []
            for i in range(r):
                num = min(c, i + 1) if k == 6 else c
                row = cell * num + bytes((c - num) * 4)
                real.append(row)
                full.append(row + bytes((-c % 32) * 4))
            x = b"".join(real) * (b * h)
            y = (b"".join(full) + bytes((-r % 32) * (c + (-c % 32)) * 4)) * (b * h)
            size += len(x) // 4
            pad += (len(y) - len(x)) // 4
            expected.append(
                f"FILL CHECK {len(expected) + 1} {len(x) // 4} {hashlib.sha256(x).hexdigest()} {hashlib.sha256(y).hexdigest()}"
            )
    expected.append(f"PASS FILL {len(expected)} {size} {pad}")
    return expected


def transcript(lines):
    env = "PASS environment 1chip {'torch': '2.11.0+cpu', 'safetensors': '0.8.0'}"
    markers = [
        r
        for r in lines
        if r.lstrip().startswith(("TARGET", "FILL", "PAGES", "PASS", "EXIT"))
    ]
    return markers[1:] if markers[:1] == [env] else markers


def probe(lines):
    expected = probe_sequence()
    check(
        lines[-1:] == ["EXIT 0"]
        and not any(
            x in line
            for x in ("Traceback (", "TT_FATAL", "[tt-metal] signal", " ERROR:")
            for line in lines
        ),
        "probe failed",
    )
    actual = transcript(lines)
    check(actual == ["TARGET 1chip [0]", *expected, "EXIT 0"], "probe bytes")
    print(expected[-1])


def events(rows, n, mode):
    """Require an uninterrupted numbering, correct geometry and a closed step."""
    check(mode in ("host", "device") and 1 <= n <= 100, "mode or step")
    check(
        rows[:1] == [f"BEGIN LINKED {n}"] and rows[-1:] == [f"DONE LINKED {n}"], "range"
    )
    trace = []
    totals = Counter()
    for row in rows[1:-2]:
        if not row.lstrip().startswith("FILL"):
            continue
        fields = row.split()
        check(
            len(fields) == 10
            and fields[:3] == ["FILL", str(n), str(len(trace) + 1)]
            and " ".join(fields) == row,
            "literal order",
        )
        _, _, _, label, b, h, r, c, bits, lower = fields
        shape = tuple(map(int, (b, h, r, c)))
        check(
            all(
                1 <= x <= 1024 and str(x) == s
                for x, s in zip(shape, (b, h, r, c), strict=True)
            ),
            "shape",
        )
        i = int(bits, 16)
        check(
            len(bits) == 8 and f"{i:08x}" == bits and (i & 0x7F800000) != 0x7F800000,
            "finite FP32",
        )
        check(lower == str(int(label == "scan_link")), "triangle")
        totals[label] += math.prod(shape)
        trace.append(" ".join(fields[3:]))
    check(
        trace and rows[-2] == f"FILLED {n} {mode} {len(trace)} {totals.total()}",
        "summary",
    )
    return trace, totals


def validate(lines, first, end, mode, reference):
    check(1 <= first <= end <= 100, "interval")
    if mode is None:
        check(
            not any(r.lstrip().startswith("FILL") for r in lines),
            "unexpected device fill",
        )
        return
    check(bool(reference), "missing fill reference")
    check(
        [r for r in lines if r.lstrip().startswith(("BEGIN LINKED", "DONE LINKED"))]
        == [
            f"{event} LINKED {n}"
            for n in range(first, end + 1)
            for event in ("BEGIN", "DONE")
        ],
        "fill interval",
    )
    check(
        sum(r.lstrip().startswith("FILL") for r in lines)
        == (len(reference) + 1) * (end - first + 1),
        "fill count",
    )
    for n in range(first, end + 1):
        i = lines.index(f"BEGIN LINKED {n}")
        j = lines.index(f"DONE LINKED {n}")
        trace, totals = events(lines[i : j + 1], n, mode)
        check(trace == reference, "unexpected FP32 literal")
        print(
            "LITERALS CHECKED", n, mode, len(trace), totals.total(), totals.total() * 4
        )


def locked_trace(path):
    data = path.read_bytes()
    check(
        hashlib.sha256(data).hexdigest()
        == "5321b78454bdcffd4290ac6ee30f0cf90e3349a653e2ccde92ef78941bccd0f1",
        "literal reference",
    )
    return data.decode("ascii").splitlines()


def pages(lines, path):
    """Derive each padded page directly from the locked FP32 bit pattern."""
    trace = locked_trace(path)
    stream = hashlib.sha256()
    expected = ["TARGET 1chip [0]"]
    total = logical = 0
    for i, row in enumerate(trace, 1):
        _, b, h, r, c, bits, lower = row.split()
        b, h, r, c = map(int, (b, h, r, c))
        word = struct.pack("<I", int(bits, 16))
        w = c + (-c % 32)
        data = bytearray()
        for j in range(r):
            end = min(j + 1, c) if lower == "1" else c
            data.extend(word * end + bytes(4 * (w - end)))
        data.extend(bytes(4 * w * (-r % 32)))
        stream.update(data * (b * h))
        logical += b * h * r * c
        total += len(data) * b * h // 4
        if i % 32 == 0 or i == len(trace):
            expected.append(f"PAGES {i} {logical} {total} {stream.hexdigest()}")
    expected.append(f"PASS PAGES {len(trace)} {logical} {total - logical}")
    check(
        lines[-1:] == ["EXIT 0"]
        and not any(
            x in line
            for line in lines
            for x in ("Traceback (", "TT_FATAL", "[tt-metal] signal", " ERROR:")
        ),
        "page replay failed",
    )
    check(
        transcript(lines) == expected + ["EXIT 0"],
        "page transcript",
    )
    print(*expected[-2:], sep="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--pages", action="store_true")
    args = ap.parse_args()
    lines = args.log.read_text().splitlines()
    if args.pages:
        pages(lines, Path(__file__).with_name("fills44.tsv"))
    else:
        probe(lines)
