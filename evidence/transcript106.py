"""Additional log semantics and source checks for the sealed evidence."""

import re

from snapshot67 import require, sha

import batch103
import regression105
from holdout104 import WRITER

TAGS = {
    "TRANSFER",
    "ROW",
    "MAPPED",
    "GPU",
    "DONE",
    "STEP",
    "READBACK",
    "WRITER",
    "SAVE",
    "RELOAD",
    "CUDA",
    "COMPLETE",
    "OPT",
    "ABSOLUTE",
    "BATCH",
    "OP",
    "SLOTS",
    "LINK",
    "ADAM",
    "CAPTURED",
    "WARM",
    "REFERENCE",
    "IDLE",
    "SAMPLE",
}


def events(text):
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] in TAGS:
            require(
                line == line.strip() and "\t" not in line and "  " not in line,
                "event spacing",
            )
            rows.append(line)
        elif re.match(r"^[A-Z][A-Z_]+(?:\s|$)", line.lstrip()):
            raise ValueError("unknown event")
    require(
        "Traceback" not in text
        and "| fatal" not in text
        and "AssertionError" not in text,
        "worker failure",
    )
    return rows


def check_map(row, mode):
    pid = row.split()[1] if len(row.split()) >= 2 else ""
    require(re.fullmatch("[1-9][0-9]*", pid), "PID")
    expected = ["MAPPED", pid]
    if mode not in ("g3", "warm"):
        expected.append("libttsim_bh.so")
    expected.append(batch103.SIM)
    if mode in ("g3", "history", "warm"):
        expected.append(regression105.CANDIDATE)
    require(row == " ".join(expected), "MAPPED")


def trace105(raw, role):
    rows = events(raw)
    require(rows and rows[-1] == "DONE " + role, "end")
    if role == "gpu":
        require(
            rows[0].startswith("IDLE ")
            and rows[1] == "GPU 2.14.1+cu130 13.0 NVIDIA GeForce RTX 5090",
            "GPU",
        )
        rows = rows[2:-1]
    else:
        check_map(rows[0], role)
        rows = rows[1:-1]
    block = ["TRANSFER"] * 96 + (["TRANSFER"] * 32 + ["ROW"] * 32) * 4
    sequences = {
        "gpu": block,
        "simulate": (["WRITER"] + block) * 2,
        "g3": ["READBACK"] * 3 + ["READBACK", "STEP"] * 8,
        "history": ["ROW"] * 102 + ["SAVE"] + ["ROW"] * 50 + ["RELOAD"] + ["ROW"] * 50,
    }
    require([r.split()[0] for r in rows] == sequences[role], "event order")
    if role == "simulate":
        require(
            [r for r in rows if r.startswith("WRITER ")]
            == ["WRITER old " + WRITER, "WRITER candidate " + regression105.CANDIDATE],
            "writer",
        )


def launch_events(log, role):
    status = [r for r in log.splitlines() if r.strip().split()[:1] == ["EXIT"]]
    require(status == ["EXIT 0"] and log.splitlines()[-1] == "EXIT 0", "termination")
    names = [r for r in log.splitlines() if r.strip().split()[:1] == ["JOB"]]
    require(
        len(names) == 1
        and names[0] == log.splitlines()[0]
        and names[0].split()[2] == role,
        "invocation",
    )


def report(table, log):
    import csv

    lines = log.splitlines()
    require(lines[-1] == "PASS " + sha(table), "table pin")
    expected = [
        "OLD_DIFF w m v 2091 14603 0 signed 2048 1920 0",
        "SAMPLE A old_diff 8323 old_exact_cases 9 candidate 16",
        "SAMPLE B old_diff 8371 old_exact_cases 9 candidate 16",
        "MATCH 393216 86ae8255acaee7e7e08a4357292af947c6584954173b419656b7f08f1bd13fec",
        "G3 4799424 345ea773c95d726b4cecdbce15dd91879ddf3f6f43091a4560d3082d95fad067",
        "HISTORY 344064 307200 RELOAD 153600 e2f881b2d46b7aa5cd10a1b5862ba1f40516ed526d714d2418ab07684d71c5e2",
    ]
    require(lines[-7:-1] == expected, "result lines")
    counts = {tag: [0, 0] for tag in "wmv"}
    for row in csv.DictReader(table.decode().splitlines(), delimiter="\t"):
        signed = int(row["sign_only"])
        delta = int(row["old_diff"])
        require(0 <= signed <= delta <= int(row["words"]) == 1024, "word count")
        key = row["field"]
        counts[key][0] += delta
        counts[key][1] += signed
    require(
        counts == {"w": [2091, 2048], "m": [14603, 1920], "v": [0, 0]}, "state totals"
    )
