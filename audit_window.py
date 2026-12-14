"""Verify isolated one-chip updates against the stored CPU replay and scan probes."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_linked import WIDTH, verify_step
from audit_live import FIELDS, HERE, check, digest, filtered, same, sha


def events(lines, n, kf):
    check(lines[-1:] == ["EXIT 0"], "exit")
    check(
        not any(
            "Traceback (" in row
            or row.lstrip() != row
            and row.lstrip().startswith(("WINDOW ", "EXIT ", "TARGET "))
            for row in lines
        ),
        "failure or indented record",
    )
    check(
        filtered(
            lines,
            (
                "TARGET ",
                "BEGIN LINKED ",
                "DOT scan.",
                "WINDOW ",
                "DONE LINKED ",
                "EXIT ",
                "FF dlog ",
            ),
        )
        == [
            "TARGET 1chip [0]",
            f"BEGIN LINKED {n}",
            "DOT scan.forward 32 32",
            "WINDOW FORWARD " + kf,
            "DOT scan.du 32 32",
            "DOT scan.da 32 32",
            "FF dlog 768 768 -",
            "WINDOW REVERSE",
            f"DONE LINKED {n}",
            "EXIT 0",
        ],
        "window execution",
    )


def audit(folder, cpu, probe, n):
    check(n in (80, 86), "challenge step")
    table = (HERE.parent / "p150-distributed/cpu23.tsv").read_text().splitlines()
    check([int(r.split()[0]) for r in table] == list(range(3, 101)), "CPU table")
    previous = cpu / f"step{n - 1}" / "result.safetensors"
    reference = cpu / f"step{n}"
    lines = (folder / "raw.log").read_text().splitlines()
    (begin,) = filtered(probe, f"BEGIN SCAN {n} ")
    (end,) = filtered(probe, f"END SCAN {n} ")
    events(lines, n, begin.split()[3])
    verify_step(lines, folder, n, previous, table[n - 4].split()[2])
    count = 0
    for idx, (label, keys) in enumerate(
        (
            ("forward", [*WIDTH, "cores"]),
            ("result", ["loss", "out", "dx", "g", *FIELDS]),
        ),
        1,
    ):
        name = label + ".safetensors"
        check(sha(reference / name) == table[n - 3].split()[idx], "CPU " + name)
        a, b = load_file(folder / name), load_file(reference / name)
        if idx == 1:
            check(digest(a["state"]) == end.split()[3], "isolated state")
        for key in keys:
            same(a[key], b[key], key)
            count += a[key].numel()
    check(count == 950785, "word count")
    print("PASS WINDOW", n, len(WIDTH) + 8, count, sha(folder / "raw.log"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    (isolated,) = args.logs.glob("g325-1chip-*/raw.log")
    probe = isolated.read_text().splitlines()
    check(
        probe[-1:] == ["EXIT 0"] and filtered(probe, "TARGET ") == ["TARGET 1chip [0]"],
        "probe",
    )
    for n in (80, 86):
        (job,) = args.logs.glob(f"g325-step{n}-*")
        audit(job, args.logs / "g323-cpu-152810", probe, n)
