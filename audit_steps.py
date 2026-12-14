"""Check the complete trace, including all parameter spans, before reducing the log."""

import hashlib
import re
import sys
from pathlib import Path

from g3_gradient import load_gradient
from g3_update import N
from two_steps import KEYS, digest, load_state

# Independently regenerated on WSL from inputs only (and from the checkpoint for the suffix).
REFERENCE = "bd818fef6f610fbc8d38e5e655d2be212fc96ff38e5b7c7eb56356ab449c8391"


def parse(rows, restart, spans):
    lines = iter(rows)

    def expect(prefix):
        line = next(lines, None)
        if line != prefix:
            raise ValueError(f"expected {prefix!r}, got {line!r}")

    def event(prefix):
        row = next(lines, "")
        if not re.fullmatch(prefix + r" [0-9a-f]{64}", row):
            raise ValueError(row)
        return row

    saved = None
    if restart:
        saved = event("RELOADED 50").split()[-1]
    first = 51 if restart else 1
    records = []
    for step in range(first, 101):
        expect(f"BEGIN {step}")
        for key in ("w", "m", "v"):
            for name, start, end in spans:
                expect(
                    f"PARAM update{step} {key} {name} {start} {end} {end - start} {end - start}"
                )
            expect(f"FIELD update{step} {key} {N} {N} 21 21 -")
        row = event(f"MATCH {step} [0-9a-f]{{8}} {N}")
        loss = int(row.split()[2], 16)
        if loss >= 0x7F800000 or row.split()[-1] == "0" * 64:
            raise ValueError("invalid MSE or digest")
        records.append(row)
        if step == 50:
            saved = event("SAVED 50").split()[-1]
    expect(f"DONE real steps {101 - first}")
    if next(lines, None) is not None:
        raise ValueError("extra rows")
    return saved, records


def audit(path, restart, spans):
    """Structural parser for historical extracted logs. Does not certify provenance."""
    return parse(Path(path).read_text().splitlines(), restart, spans)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_run(folder, role, receipt, code):
    raw = (folder / f"{role}.raw").read_bytes()
    action, nonce, source, status, raw_hash = receipt.split()
    if (action, source, status, raw_hash) != (
        role,
        code,
        "0",
        sha(raw),
    ) or not re.fullmatch("[0-9a-f]{32}", nonce):
        raise ValueError("runner receipt")
    lines = raw.decode().splitlines()
    if any(
        re.search(
            r"Traceback|TT_FATAL|\|\s*(?:error|critical)\s*\|", line, re.IGNORECASE
        )
        for line in lines
    ):
        raise ValueError("runtime error")
    markers = (
        "PROCESS",
        "SECOND_MOMENT",
        "BEGIN",
        "MATCH",
        "FIELD",
        "PARAM",
        "DONE",
        "RELOADED",
        "SAVED",
        "RUN_STEP",
    )
    events = [i for i, line in enumerate(lines) if line.lstrip().startswith(markers)]
    if not events:
        raise ValueError("no events")
    begin, end = events[0], events[-1]
    if not any("TTSimTTDevice chip_id=0 " in line for line in lines[:begin]) or not any(
        "Cluster destructor completed" in line for line in lines[end + 1 :]
    ):
        raise ValueError("missing simulator lifecycle")
    proc = lines[begin].split()
    if (
        len(proc) != 5
        or proc[:3] != ["PROCESS", role, nonce]
        or not re.fullmatch("[1-9][0-9]*", proc[3])
        or proc[4] != code
    ):
        raise ValueError("process identity")
    if lines[begin + 1] != "SECOND_MOMENT refined":
        raise ValueError("optimizer mode")
    trace = []
    rows = iter(lines[begin + 2 : end + 1])
    for line in rows:
        trace.append(line)
        if line.startswith("MATCH "):
            _, step, _, _, fingerprint = line.split()
            tag = sha(f"{nonce}/{step}/{fingerprint}".encode())
            if next(rows, None) != f"RUN_STEP {step} {tag}":
                raise ValueError("step not bound to this run")
    return (nonce, proc[3]), trace


def verify(folder):
    folder = Path(folder)
    spans = load_gradient()[2]
    first, before, second, after = (folder / "runner.log").read_text().splitlines()
    path = folder / "step50.safetensors"
    if before != after or before != sha(path.read_bytes()):
        raise ValueError("checkpoint file changed")
    state = load_state(path, 50, spans)
    code = sha(Path(__file__).with_name("two_steps.py").read_bytes())
    run1, main = read_run(folder, "checkpoint", first, code)
    run2, resume = read_run(folder, "resume", second, code)
    if run1[0] == run2[0] or run1[1] == run2[1]:
        raise ValueError("process identity reused")
    saved, updates = parse(main, False, spans)
    reloaded, suffix = parse(resume, True, spans)
    if (
        saved != reloaded
        or updates[50:] != suffix
        or saved != digest(*(state[k] for k in KEYS))
    ):
        raise ValueError("restart differs")
    summary = "".join(
        line + "\n"
        for line in main + resume
        if line.startswith(("MATCH ", "SAVED ", "RELOADED ", "DONE "))
    )
    if sha(summary.encode()) != REFERENCE:
        raise ValueError("WSL reference mismatch")
    print(
        "PASS 100 updates, 50 replays, 21 tensors per field, 3 fields,",
        3 * N,
        "words per update",
    )
    print("PASS runner receipts, checkpoint and reference", REFERENCE)


if __name__ == "__main__":
    verify(*sys.argv[1:])
