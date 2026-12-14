"""Validate rank assignment and compare output fingerprints across the two simulated links."""

import argparse
import hashlib
import re
from pathlib import Path

from audit_live import HERE, check, filtered, record

BATCHES = ((1, 2, 3, 5), (63, 96, 99, 100))
WORDS = {"prob": 32768, "gate": 512, "silu": 16384, "sigmoid": 16384, "loss": 1}


def validate(lines, target):
    check(filtered(lines, "TARGET ") == [f"TARGET {target} [0, 2, 3, 1]"], "ranks")
    check(filtered(lines, "DONE MESH ") == [f"DONE MESH {target}"], "completion")
    pinned = filtered((HERE / "series16.log").read_text().splitlines(), "MATCH ")[:100]
    check(filtered(lines, "MATCH ") == pinned, "trajectory")
    events = iter(filtered(lines, ("INPUT ", "EXACT mesh.", "OUTPUT ")))
    hashes = []
    for batch in BATCHES:
        header = "INPUT " + " ".join(map(str, batch)) + " "
        line = next(events, "")
        check(re.fullmatch(header + "[a-f0-9]{64}", line), "batch")
        hashes.append(line)
        for name, count in WORDS.items():
            for rank, n in enumerate(batch):
                expected = f"EXACT mesh.{n}.{rank}.{name} {count} {count} -"
                check(next(events, "") == expected, expected)
            line = next(events, "")
            check(re.fullmatch(f"OUTPUT {name} [a-f0-9]{{64}}", line), name)
            hashes.append(line)
    check(next(events, None) is None, "extra")
    return hashes


def audit(logs):
    previous = None
    for cables in (8, 4):
        role = f"mesh{cables}"
        lines, folder = record(logs, role)
        target = f"p150x4-{cables}c"
        hashes = validate(lines, target)
        if previous is not None:
            check(previous == hashes, "wiring mismatch")
        previous = hashes
        raw = logs / (folder.name + ".log")
        print("RAW", raw.name, hashlib.sha256(raw.read_bytes()).hexdigest())
        print(
            *filtered(
                lines,
                (
                    "PASS environment",
                    "TARGET ",
                    "INPUT ",
                    "EXACT mesh.",
                    "OUTPUT ",
                    "DONE MESH ",
                    "EXIT ",
                ),
            ),
            sep="\n",
        )
    print(
        "MATCHED",
        sum(WORDS.values()) * 8,
        "words per topology, 2 inputs and 10 outputs (SHA-256)",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("logs", type=Path)
    audit(p.parse_args().logs)
