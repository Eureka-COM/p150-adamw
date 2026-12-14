"""Check the complete trace, including all parameter spans, before reducing the log."""

import re
import sys
from pathlib import Path

from g3_gradient import load_gradient
from g3_update import N


def audit(path, restart, spans):
    lines = iter(Path(path).read_text().splitlines())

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
        records.append(event(f"MATCH {step} [0-9a-f]{{8}} {N}"))
        if step == 50:
            saved = event("SAVED 50").split()[-1]
    expect(f"DONE real steps {101 - first}")
    if next(lines, None) is not None:
        raise ValueError("extra rows")
    return saved, records


def verify(main, resume):
    spans = load_gradient()[2]
    saved, updates = audit(main, False, spans)
    reloaded, suffix = audit(resume, True, spans)
    if saved != reloaded or updates[50:] != suffix:
        raise ValueError("restart differs")
    print(
        "PASS 100 updates, 50 replays, 21 tensors per field, 3 fields,",
        3 * N,
        "words per update",
    )


if __name__ == "__main__":
    verify(*sys.argv[1:])
