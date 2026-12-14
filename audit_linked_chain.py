"""Audit only an explicitly selected, completed prefix of run_linked.sh, offline."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_linked import verify_step
from audit_live import check, filtered, sha, state_hash

FOUR = "7f7cff0d44b080cb59f91bcf3b31df667f6dfa235a1bccc421def831905aa559"
FILES = {"raw.log"} | {
    f"{part}.safetensors" for part in ("forward", "front", "back", "read", "result")
}


def manifest(path):
    # Interpret basename only. The archive can be copied off the simulator host.
    seen = set()
    for row in (path / "SHA256SUMS").read_text().splitlines():
        expected, name = row.split("  ", 1)
        local = Path(name).name
        check(local in FILES and local not in seen, "inventory")
        check(sha(path / local) == expected, local)
        seen.add(local)
    check(seen == FILES, "missing evidence")


def terms(lines):
    check(
        filtered(lines, "TERM ")
        == [f"TERM {k} 8192 8192 -" for k in ("down", "left", "right")],
        "unmerged terms",
    )
    check(lines[-1:] == ["EXIT 0"] and filtered(lines, "EXIT ") == ["EXIT 0"], "exit")
    check(not any("Traceback (most recent call last)" in l for l in lines), "exception")


def witness(lines, n, stamp, reference):
    # The optimizer-only record and the CPU-only record have separate origins.
    check(2 <= n <= 100 and len(reference) == 200, "CPU range")
    match, state = reference[2 * n - 2 : 2 * n]
    check(
        match.startswith(f"MATCH {n} ")
        and filtered(lines, "MATCH ") == [reference[2 * n - 4], match],
        "CPU match",
    )
    check(
        state == f"STATE {n} {stamp}" and filtered(lines, "STATE ") == [state],
        "CPU state",
    )


def audit(folder, previous, end):
    check(5 <= end <= 100, "requested range")
    reference = Path(__file__).with_name("cpu22.log").read_text().splitlines()
    expected = FOUR
    events = [
        line.split(" ", 1)[1]
        for line in (folder / "progress.log").read_text().splitlines()
    ]
    # An unfinished next step has no COMPLETE marker and is never counted here.
    check(events[0] == "START 5 100", "start")
    pairs = filtered(events, ("BEGIN ", "COMPLETE ", "FAILED ", "EXIT "))
    for n in range(5, end + 1):
        path = folder / f"step{n}"
        manifest(path)
        lines = (path / "raw.log").read_text().splitlines()
        terms(lines)
        verify_step(lines, path, n, previous, expected)
        previous = path / "result.safetensors"
        stamp = state_hash(load_file(previous))
        witness(lines, n, stamp, reference)
        i = 2 * (n - 5)
        check(
            pairs[i : i + 2]
            == [f"BEGIN {n} {expected}", f"COMPLETE {n} STATE {n} {stamp}"],
            "progress",
        )
        expected = sha(previous)
    print("PASS completed prefix", 5, end, "updates", end - 4, "last_sha256", expected)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("previous", type=Path, help="archived step 4 result")
    ap.add_argument("end", type=int)
    args = ap.parse_args()
    torch.set_num_threads(1)
    audit(args.folder, args.previous, args.end)
