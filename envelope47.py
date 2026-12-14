"""Validate launcher receipts and archived step order without running any tensor code."""

import re


def validate(run, pin):
    if any((run / name).read_bytes() != b"0\n" for name in ("exit.txt", "tee.txt")):
        raise ValueError("execution or log capture failed")
    lines = (run / "raw.log").read_text().splitlines()
    if any(
        any(
            mark in line
            for mark in (
                "Traceback (",
                "TT_FATAL",
                "KeyboardInterrupt",
                "[tt-metal] signal",
            )
        )
        for line in lines
    ):
        raise ValueError("interrupted run")
    messages = [line for line in lines if line.lstrip().startswith("SAVED")]
    events = (run / "events.txt").read_text().splitlines()
    if (
        len(events) != 102
        or events[0] != "INPUT " + pin
        or events[-1] != "DONE 100"
        or len(messages) != 100
    ):
        raise ValueError("wrong input, event count or termination")
    for n, (row, logged) in enumerate(zip(events[1:-1], messages, strict=True), 1):
        if not re.fullmatch(rf"STEP {n} [0-9a-f]{{64}} [0-9a-f]{{64}}", row):
            raise ValueError(f"bad step {n}")
        if logged != f"SAVED {n} " + row.split()[-1]:
            raise ValueError(f"transcript mismatch at step {n}")
    return events
