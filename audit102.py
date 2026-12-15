"""Replay the two sealed AdamW workers from raw files with no device access."""

import argparse
import json
import math
import struct
from pathlib import Path

from block65 import PARAMS
from snapshot67 import SIZE, require, sha

from pages85 import PIN
from zero102 import SIM, STEPS, inputs

HERE = Path(__file__).resolve().parent
FREEZE = "8134cd60396a5f24a485e25ba3e99ad908ed754a"
N = 199976


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def check_transition(old, new, step):
    w, m, v = old
    a, b, c = new
    require(all(map(math.isfinite, (*old, *new))), "finite")
    decayed = f32(w * f32(1 - 5e-4 * 0.01))
    if step == 1:
        require(a == decayed and w != a and b == c == 0, "cold")
    elif step == 2:
        require(b != 0 and c > 0, "pulse")
    else:
        require(0 < abs(b) < abs(m) and 0 < c < v, "history")
        require(b == f32(m - m * f32(0.1)) and c == f32(v * f32(0.99)), "recurrence")
        require(a != decayed, "weight history")
    return a != decayed


def check_pair(a, b, width, label):
    require(len(a) == len(b) == width and width > 0 and width % 4 == 0, "size")
    require(a == b, label)
    require(all(math.isfinite(x) for (x,) in struct.iter_unpack("<f", a)), "finite")
    return sha(a)


def sealed(folder, mode, pins):
    require(folder.name.startswith("zero102-" + mode + "-"), "mode")
    names = {
        "launch.log",
        "raw.log",
        "freeze",
        "zero102.py",
        "ZERO102.md",
        "code.sha256",
    }
    names.update(f"{mode}/{n}.bin" for n in range(1, 5))
    if mode == "cuda":
        names.add("monitor.csv")
    else:
        names.update(k for k in pins if k.startswith("generated/"))
    require(
        set(pins)
        == names
        == {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()},
        "manifest",
    )
    for key, pin in pins.items():
        require(sha((folder / key).read_bytes()) == pin, key)
    for key in ("zero102.py", "ZERO102.md"):
        require(sha((HERE / key).read_bytes()) == pins[key], "source")
    for line in (folder / "code.sha256").read_text().splitlines():
        pin, name = line.split("  ")
        require(sha((HERE.parent / name).read_bytes()) == pin, name)
    log = (folder / "launch.log").read_text().splitlines()
    require(
        log[0].split()[:3] == ["JOB", folder.name, mode]
        and log[2] == FREEZE == (folder / "freeze").read_text().strip()
        and log[-1] == "EXIT 0",
        "job",
    )
    raw = (folder / "raw.log").read_text()
    require("Traceback" not in raw and "| fatal" not in raw, "runtime")
    w, grads = inputs()
    events = ["INPUT " + " ".join(sha(x) for x in (w, *grads))]
    if mode == "simulate":
        require(
            "TTSimTTDevice chip_id=0" in raw and "architecture: blackhole" in raw,
            "device",
        )
        (mapped,) = [s for s in raw.splitlines() if s.startswith("MAPPED ")]
        require(mapped.split()[2:] == ["libttsim_bh.so", SIM, PIN], "runtime pins")
    else:
        require("CUDA 2.14.1+cu130 13.0 NVIDIA GeForce RTX 5090" in raw, "GPU")
        samples = [
            tuple(map(int, s.split(",")))
            for s in (folder / "monitor.csv").read_text().splitlines()
        ]
        require(
            samples and all(0 <= u < 45 and 0 <= v < 0.45 * t for u, v, t in samples),
            "monitor",
        )
        print(
            "GPU", len(samples), max(s[0] for s in samples), max(s[1] for s in samples)
        )
    for n, tag in enumerate(STEPS, 1):
        if mode == "simulate":
            events.append(f"LAUNCH {n} {sha(grads[n - 1])}")
        events.append(f"STATE {n} {tag} " + pins[f"{mode}/{n}.bin"])
    events.append("DONE " + mode)
    require(
        events
        == [
            s
            for s in raw.splitlines()
            if s.startswith(("INPUT ", "LAUNCH ", "STATE ", "DONE "))
        ],
        "order",
    )
    return folder / mode


def run(root):
    pins = json.loads((HERE / "zero102.json").read_text())
    require(len(pins) == 2, "jobs")
    cuda, sim = [
        sealed(root / name, mode, pins[name])
        for name, mode in zip(sorted(pins), ("cuda", "simulate"), strict=True)
    ]
    w, grads = inputs()
    require(
        len(set(grads)) == 2 and grads[0] == grads[2] == grads[3] == bytes(SIZE),
        "zero pattern",
    )
    require(
        all(math.isfinite(x) and x != 0 for (x,) in struct.iter_unpack("<f", grads[1])),
        "pulse",
    )
    before = struct.unpack(f"<{3 * N}f", w + bytes(2 * SIZE))
    rows = ["step\tcase\tfield\tparameter\tbyte_offset\twords\tshared_sha256"]
    for n, tag in enumerate(STEPS, 1):
        a, b = [(folder / f"{n}.bin").read_bytes() for folder in (cuda, sim)]
        require(len(a) == len(b) == 3 * SIZE, "record")
        offset = 0
        for field in "wmv":
            for name, _, shape in PARAMS.values():
                width = 4 * math.prod(shape)
                sl = slice(offset, offset + width)
                pin = check_pair(a[sl], b[sl], width, f"{n} {field} {name}")
                rows.append(
                    f"{n}\t{tag}\t{field}\t{name}\t{offset}\t{width // 4}\t{pin}"
                )
                offset += width
        require(offset == len(a), "coverage")
        after = struct.unpack(f"<{3 * N}f", b)

        def triples(x):
            return zip(x[:N], x[N : 2 * N], x[2 * N :], strict=True)

        different = sum(
            check_transition(old, new, n)
            for old, new in zip(triples(before), triples(after), strict=True)
        )
        print("MATCH", n, tag, 3 * N, sha(b), "vs_decay_only", different)
        before = after
    require(len(rows) == 253, "groups")
    print("ZERO", 9 * N, "TOTAL", 12 * N, "GROUPS", len(rows) - 1)
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = run(args.root).encode()
    path = HERE / "zero102.tsv"
    if args.write:
        path.write_bytes(data)
    require(path.read_bytes() == data, "published table")
    print("PASS", sha(data))
