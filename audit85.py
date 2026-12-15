"""Offline comparison with the original RTX states. The writer never reads these."""

import sys
from pathlib import Path
from struct import iter_unpack

from audit70 import monitor
from audit_norm50 import read, tensors
from probe_block65 import layout
from snapshot67 import require, sha

import pages85 as spec
from isolate85 import isolate
from serial85 import source

JOB = "g385-update-061926"
LOG = "9701d4688509052604b72d4b13b9d35bb48d4e9703d9d59b727c5eaa94551c6f"
MANIFEST = "c504a1b70473e2dd5e01a18ba9741618ca22f9e58d4bba81dadbeb61873b7431"
MOCK = {
    "g385-mock-fast-061722.log": "ab6375414754dedc7950891b65953d3d087a0323242ad11b020add54a02c1660",
    "g385-mock-slow-061730.log": "34bacf16ae41c8201203b547a89fd0d9a2c306a79951ae893dc7c687f386d7c5",
}
UPLOAD = {
    "g385-upload-slow-062205.log": "297b4a503ce7e9d39d936e1db21f3616c8a02c5704c4f1eb5c32bb3489c5431b",
    "g385-upload-fast-062213.log": "b601c1299538a9c46c26bd60118c4504edcc6621dc7fee5ad4f4bc1c7b115f73",
}
FIELDS = ("w", "m", "v")


def trace(folder, logs):
    lines = read(Path(__file__).with_name("run85.log"), LOG).decode().splitlines()
    [proc] = [s.split() for s in lines if s.startswith("PROCESS full ")]
    require(
        proc[-1] == "5090" and lines[-1] == "EXIT 0" and "SAVED 101" in lines, "process"
    )
    require(
        [s for s in lines if s.startswith(("START ", "END "))]
        == [f"START full {proc[3]}", f"END full {proc[3]} 0"]
        == (folder / "phases.tsv").read_text().splitlines(),
        "phase",
    )
    for row in read(folder / "source.sha256", MANIFEST).decode().splitlines():
        stamp, name = row.split("  ")
        read(folder / name, stamp)
    code = source().encode()
    require(
        (folder / "serial85.cu").read_bytes() == code
        and f"{sha(code)}  serial85.cu" in lines,
        "source",
    )
    stats = monitor((folder / "monitor.csv").read_text())
    require(f"MONITOR {' '.join(map(str, stats))}" in lines, "monitor")
    print("MONITOR", *stats)
    raw = Path(__file__).with_name("slots85.log").read_bytes()
    slots = raw.decode().splitlines()
    spec.capture(slots)
    require(
        (folder / "slots85.log").read_bytes() == raw
        and f"INPUT {spec.INPUT} {spec.GRAD} {sha(raw)}" in lines,
        "inputs",
    )
    for name, pin in MOCK.items():
        log = read(logs / name, pin).decode().splitlines()
        require(
            log[-1] == "EXIT 0"
            and [
                l
                for l in log
                if l.startswith(("WRITER ", "CORE ", "CONFIG ", "PASS ", "EXIT "))
            ]
            == slots,
            "mock",
        )
        for f in (
            "probe85.py",
            "tiled66.py",
            "tiled66.cpp",
            "adam52.cpp",
            "sqrt51.cpp",
        ):
            require(f"{sha(Path(__file__).with_name(f).read_bytes())}  {f}" in log, f)
    print("MOCK fast and slow 101 updates each, 6464 workers, 22826 tiles")
    steps = [s for s in lines if s.startswith("STEP ")]
    for name, pin in UPLOAD.items():
        log = read(logs / name, pin).decode().splitlines()
        for f in ("device85.py", "pages85.py"):
            require(f"{sha(Path(__file__).with_name(f).read_bytes())}  {f}" in log, f)
        require(
            [s for s in log if s.startswith(("MOCK_UPLOAD ", "DONE ", "EXIT "))]
            == ["MOCK_UPLOAD " + " ".join(s.split()[1:4]) for s in steps]
            + ["DONE mock 101", "EXIT 0"],
            "upload",
        )
    print("MOCK inputs fast and slow 101 gradient hashes each")
    return steps


def packed(row):
    # Build each expected face directly from contiguous reference row fragments.
    require(len(row) == spec.SIZE, "state shape")
    out = bytearray(spec.BANK)
    base = dest = 0
    for h, w in spec.SHAPES:
        for top in range(0, h, 32):
            for left in range(0, w, 32):
                for dy, dx in ((0, 0), (0, 16), (16, 0), (16, 16)):
                    cols = min(16, w - left - dx)
                    if cols > 0:
                        for i in range(min(16, h - top - dy)):
                            start = base + 4 * ((top + dy + i) * w + left + dx)
                            j = dest + 64 * i
                            out[j : j + 4 * cols] = row[start : start + 4 * cols]
                    dest += 1024
        base += 4 * h * w
    require(base == spec.SIZE and dest == spec.BANK == len(out), "tile size")
    return out


def compare(raw, ref, label):
    require(len(raw) == 3 * spec.BANK, "length")
    for i, key in enumerate(FIELDS):
        part = raw[i * spec.BANK : (i + 1) * spec.BANK]
        expected = packed(ref[key])
        if part != expected:
            j = (
                next(
                    j
                    for j, (a, b) in enumerate(zip(part, expected, strict=True))
                    if a != b
                )
                // 4
            )
            raise ValueError(f"{label} {key} physical tile {j // 1024} word {j % 1024}")


def references(root):
    base, pins = layout(root)
    path = root / "g344-device-215632/step1/result.safetensors"
    grad = isolate(path)
    old = tensors(read(path, spec.TT))
    for case, n in spec.CASES:
        name = (
            "same_gradient.safetensors"
            if case == "isolated"
            else f"step{n}.safetensors"
        )
        row = tensors(read(base / name, pins[name]))
        ref = {k: row[k][1] for k in FIELDS}
        require(all(row[k][0] == [spec.N] for k in FIELDS), "reference state")
        if case == "isolated":
            for k, bad in zip(FIELDS, (4941, 0, 70796), strict=True):
                prior = old[k][1]
                require(
                    len(prior) == 200704 * 4 and not any(prior[spec.SIZE :]),
                    "TT padding",
                )
                count = sum(
                    x != y
                    for x, y in zip(
                        iter_unpack("<I", prior[: spec.SIZE]),
                        iter_unpack("<I", ref[k]),
                        strict=True,
                    )
                )
                require(count == bad, "previous mismatch")
                print("OLD_TT", k, count, "mismatches")
        else:
            grad = row["g"][1]
        yield case, n, sha(grad), ref


def run(root, logs=None):
    folder = root / JOB
    lines = trace(folder, logs or root / "series85")
    read(folder / "isolated85.bin", spec.GRAD)
    template = spec.events()
    with (
        (folder / "states85.bin").open("rb") as states,
        (folder / "events85.bin").open("rb") as events,
    ):
        for line, (case, n, grad, ref) in zip(lines, references(root), strict=True):
            data = states.read(3 * spec.BANK)
            ev = events.read(len(template))
            require(
                ev == template
                and line == f"STEP {case} {n} {grad} {sha(data)} {sha(ev)}",
                "record",
            )
            compare(data, ref, (case, n))
            if case == "isolated" or n in (1, 2, 50, 100):
                print("MATCH", case, n, 3 * spec.N, sha(data), flush=True)
        require(not states.read(1) and not events.read(1), "trailing bytes")
    print("ISOLATED w m v 199976 each, 599928 total")
    print("CHAIN 100 steps, 6300 spans, 59992800 active, 9434400 positive zero padding")
    print("CHAIN 22600 tiles, 90400 reads, 67800 writes, 45200 barriers")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
