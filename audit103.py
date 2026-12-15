"""Validate captured worker files, then compare every word, including NaN payloads."""

import argparse
import json
import struct
from collections import Counter
from pathlib import Path

from snapshot67 import require, sha

from batch103 import KEYS, SIM, SPLIT, STEPS, gradient, initial, words
from pages85 import PIN
from special103 import source

HERE = Path(__file__).resolve().parent
ORIG = "8ef4d05d7e5c27888ea5760efb641402f4d5c509"
EXT = "81ebc968959ca5ed2abdd7dcb0b51e592d65d980"
SPECIAL = ("nan", "infinity", "overflow")


def unpack(data, keys, start, end):
    pos = 0
    result = {}
    for n in range(start, end + 1):
        for key in keys:
            stop = pos + 12 * words(key)
            require(stop <= len(data), "short state")
            result[n, key] = data[pos:stop]
            pos = stop
    require(pos == len(data), "tail")
    return result


def check_restart(snap, chain, replay):
    require(snap == struct.pack("<I", SPLIT) + chain[SPLIT, "long"], "saved state")
    require(
        replay == {k: v for k, v in chain.items() if k[0] > SPLIT}, "resume mismatch"
    )


def read(folder, pins, role):
    extended = role == "extended"
    mode = "cuda" if role == "gpu" else "simulate"
    require(
        set(pins)
        == {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()},
        "coverage",
    )
    for k, digest in pins.items():
        require(sha((folder / k).read_bytes()) == digest, k)
    log = (folder / "launch.log").read_text().splitlines()
    require(
        log[0].split()[:3] == ["JOB", folder.name, mode]
        and log[2] == (EXT if extended else ORIG)
        and log[-1] == "EXIT 0",
        "launch",
    )
    require(pins["BATCH103.md"] == sha((HERE / "BATCH103.md").read_bytes()), "criteria")
    require(
        pins["code.sha256"]
        == "62b59b8ca250ff05d10c48ecdae9069440710e27c2f756ecbb7d55ca5e69b5d1",
        "sources",
    )
    for row in (folder / "code.sha256").read_text().splitlines():
        pin, k = row.split("  ")
        require(sha((HERE.parent / k).read_bytes()) == pin, k)
    if extended:
        for name in ("batch103.py", "special103.py"):
            require(pins[name] == sha((HERE / name).read_bytes()), name)
    else:
        require(
            pins["batch103.py"]
            == "3057c061281de4d8ec8ae9bd5ffd2c995cd960d85e8e7c31060c056d86fb3352",
            "original",
        )
    raw = (folder / "raw.log").read_text()
    require("Traceback" not in raw and "| fatal" not in raw, "runtime")
    if mode == "cuda":
        require("CUDA 2.14.1+cu130 13.0 NVIDIA GeForce RTX 5090" in raw, "reference")
        samples = [
            tuple(map(int, line.split(",")))
            for line in (folder / "monitor.csv").read_text().splitlines()
        ]
        require(
            samples and all(0 <= u < 45 and 0 <= v < 0.45 * t for u, v, t in samples),
            "guard",
        )
        print(
            "MONITOR",
            len(samples),
            max(r[0] for r in samples),
            max(r[1] for r in samples),
        )
    else:
        (mapped,) = [r for r in raw.splitlines() if r.startswith("MAPPED ")]
        require(
            "TTSimTTDevice chip_id=0" in raw
            and "architecture: blackhole" in raw
            and mapped.split()[2:]
            == ["libttsim_bh.so", SIM, sha(source().encode()) if extended else PIN],
            "writer",
        )
    out = folder / mode
    edge = unpack((out / "edge.bin").read_bytes(), KEYS, 1, 4)
    chain = unpack((out / "chain.bin").read_bytes(), ("long",), 1, STEPS)
    events = []
    for key in (*KEYS, "long"):
        values = b"".join(
            gradient(key, i) or b"NONE"
            for i in range(1, (STEPS if key == "long" else 4) + 1)
        )
        events.append(f"FIX {key} {sha(initial(key))} {sha(values)}")
    for (n, key), data in edge.items():
        step = (0, 1, 1, 2)[n - 1] if key == "none" else n
        events.append(f"ROW {n} {key} {step} {sha(data)}")
    require(
        edge[1, "none"] == initial("none") + bytes(8192)
        and edge[2, "none"] == edge[3, "none"]
        and edge[3, "none"] != edge[4, "none"],
        "skip",
    )
    for (n, key), data in chain.items():
        events.append(f"ROW {n} long {n} {sha(data)}")
        if mode == "simulate" and n == SPLIT:
            snap = (out / "step50.bin").read_bytes()
            events.append("SAVE " + sha(snap))
    if mode == "simulate":
        replay = unpack((out / "resume.bin").read_bytes(), ("long",), SPLIT + 1, STEPS)
        check_restart(snap, chain, replay)
        events.append("RELOAD " + sha(snap))
        events.extend(
            f"ROW {n} long {n} {sha(data)}" for (n, _), data in replay.items()
        )
    events.append("DONE " + mode)
    require(
        [
            r
            for r in raw.splitlines()
            if r.startswith(("FIX ", "ROW ", "DONE ", "SAVE ", "RELOAD "))
        ]
        == events,
        "transcript",
    )
    return edge | chain


def match(a, b, exceptional=False):
    require(len(a) == len(b) > 0 and len(a) % 4 == 0, "width")
    bad = 0
    for (x,), (y,) in zip(
        struct.iter_unpack("<I", a), struct.iter_unpack("<I", b), strict=True
    ):
        if not exceptional:
            require(
                (x & 0x7FFFFFFF) < 0x7F800000 and (y & 0x7FFFFFFF) < 0x7F800000,
                "nonfinite",
            )
        bad += x != y
    return bad


def compare(reference, other, role):
    require(reference.keys() == other.keys(), "fields")
    rows = []
    mismatches = Counter()
    counts = Counter()
    for (n, key), ref in reference.items():
        raw = other[n, key]
        width = 4 * words(key)
        require(len(ref) == len(raw) == 3 * width, "length")
        for i, field in enumerate("wmv"):
            offset = slice(i * width, (i + 1) * width)
            a, b = ref[offset], raw[offset]
            bad = match(a, b, key in SPECIAL and n >= 2)
            counts[key] += words(key)
            mismatches[key] += bad
            rows.append(
                f"{role}\t{key}\t{n}\t{field}\t{words(key)}\t{bad}\t{sha(a)}\t{sha(b)}"
            )
    for key in counts:
        print(role, key, counts[key], "diff", mismatches[key])
    print(role, "TOTAL", sum(counts.values()), "diff", sum(mismatches.values()))
    return rows, {k for k, v in mismatches.items() if v}


def run(root):
    seals = json.loads((HERE / "batch103.json").read_text())
    require(len(seals) == 3, "workers")
    reference, original, extended = [
        read(root / name, seals[name], role)
        for name, role in zip(
            sorted(seals), ("gpu", "original", "extended"), strict=True
        )
    ]
    bad_rows, bad = compare(reference, original, "original")
    rows, remaining = compare(reference, extended, "extended")
    require(bad == set(SPECIAL), "original controls")
    require(not remaining, "extended mismatch")
    print("RESTART", STEPS - SPLIT, (STEPS - SPLIT) * 3 * words("long"))
    return (
        "\n".join(
            [
                "writer\tcase\tstep\tfield\twords\tdifferent\tcuda_sha256\ttt_sha256",
                *bad_rows,
                *rows,
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    table = run(args.root).encode()
    path = HERE / "batch103.tsv"
    if args.write:
        path.write_bytes(table)
    require(path.read_bytes() == table, "table")
    print("PASS", sha(table))
