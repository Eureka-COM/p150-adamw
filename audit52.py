"""Verify the shared source, arithmetic checks, update events and all 700 fields."""

import hashlib
import struct
import sys
from pathlib import Path

from adam52 import coefficients, source
from audit51 import MANIFEST, ROW, TRAJECTORY, checked, digest, require, segment

HERE = Path(__file__).resolve().parent
JOB = "g352-adam-000227"
SOURCE = "f08b2bd8f599a31dc77dd0b8c79af9be77b0efcd5e2dc60c03f9592b0f3fe4db"
LOG = "516ff5e3da697c4cf74998c76df0363809565a613835e31112f4f003779ea77d"
MONITOR = "4e4921c89c915ce65565658f8c2eaf2b7f70ee585bdfe44cf5db065482e8751a"
FILELIST = "6adea56ed5400d39604748aae7885a1d38fe1054a52023296c2661cbf214ce77"
ELF = "9b3a39edf306ce39127743864972520a315d6edfa72d0dd9489cebde05d1f229"


def events(lines):
    require(lines[-1] == "EXIT 0", "exit")
    rows = [
        line
        for line in lines
        if not line.startswith(
            ("BUILD ", "END BUILD ", "SAMPLE ", "RUNTIME ", "INPUT ", "PEAK_BYTES ")
        )
        and not line.endswith(": OK")
    ]
    head = [SOURCE + "  shared52.cu", "SHARED " + SOURCE, "BOUNDARY 60800"]
    head += [f"CHECK {i} {60800 + 65536 * i}" for i in (16, 32, 48, 64)]
    head.append("CONTROL_PASS 4255104 17020416")
    require(rows[: len(head)] == head, "controls")
    tail = ["DONE " + TRAJECTORY, "INTEGER_PASS 100", "MONITOR 135 7 2448", "EXIT 0"]
    require(rows[-len(tail) :] == tail, "termination")
    steps = rows[len(head) : -len(tail)]
    require(len(steps) == 200, "event count")
    result = []
    for n in range(1, 101):
        scalar, step = steps[2 * n - 2 : 2 * n]
        require(
            scalar == f"INTEGER {n} " + struct.pack("<7I", *coefficients(n)).hex(),
            "coefficients",
        )
        mark = f"STEP {n} f.attention f.ffn b.ffn b.attention "
        require(step.startswith(mark) and len(step) == len(mark) + 64, "step")
        result.append(step[len(mark) :])
    return result


def verify(logs, obj):
    run = logs / JOB
    data = source().encode()
    require(digest(data) == SOURCE, "common source")
    require(
        (obj / "kernel_includes.hpp").read_bytes() == b"void kernel_main();\n" + data,
        "BRISC source",
    )
    checked(obj / "brisc.elf", ELF)
    for line in checked(run / "source.sha256", FILELIST).decode().splitlines():
        pin, name = line.split()
        checked(run / name, pin)
        if name in {
            "adam52.py",
            "adam52.cpp",
            "sqrt51.cpp",
            "gpu_adam52.py",
            "gpu_train51.py",
        }:
            checked(HERE / name, pin)
    samples = [
        tuple(map(int, l.split(",")))
        for l in checked(run / "monitor.csv", MONITOR).decode().splitlines()
    ]
    require(
        len(samples) == 135
        and max(s[0] for s in samples) == 7
        and max(s[1] for s in samples) == 2448
        and all(0 <= u < 45 and 0 <= m < t * 0.45 for u, m, t in samples),
        "load",
    )
    stamps = events(checked(HERE / "train52.log", LOG).decode().splitlines())
    print("VERIFIED shared source CUDA and BRISC", SOURCE)
    print("VERIFIED controls 4255104 triples 17020416 operations")
    base = logs / "g345-5090-222419"
    rows = checked(base / "SHA256SUMS", MANIFEST).decode().splitlines()
    pins = {file: pin for pin, file in map(str.split, rows)}
    replay = checked(
        HERE / "sqrt51.log",
        "ea66b737b3e7a575452865b15effaa97eb7b6fbb07e6ef59b876f42056788878",
    )
    states = [s for s in replay.decode().splitlines() if s.startswith("STATE ")]
    whole = hashlib.sha256()
    with (run / "trajectory.bin").open("rb") as stream:
        for n, (stamp, state) in enumerate(zip(stamps, states, strict=True), 1):
            raw = stream.read(ROW)
            require(digest(raw) == stamp, "row hash")
            name = f"step{n}.safetensors"
            segment(raw, checked(base / name, pins[name]), state, n)
            whole.update(raw)
            if n in (1, 50, 71, 100):
                print("MATCH", n, stamp)
        require(not stream.read(1) and whole.hexdigest() == TRAJECTORY, "total")
    print("PASS CUDA 100 updates 700 arrays 81628900 FP32 words")
    print("PASS replay digest cross-check 100 gradients and 300 optimizer states")
    print("TT binary and source checked only")


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
