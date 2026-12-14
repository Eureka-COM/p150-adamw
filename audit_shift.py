"""Require TT interpolation provenance and full reference matches through each restart."""

import argparse
from pathlib import Path

import torch

from audit_linked import verify_step
from audit_live import check, sha

SIXTH = "c11f218a94a81ff047c7fa975a82c341c2bddd70fddafad81c201b924e3d739c"


def markers(n):
    return [
        f"BEGIN LINKED {n}",
        f"POWER FORWARD {n}",
        "EXP GRID 128",
        "SHIFT PRODUCE short",
        "KEY short.beta 256 256 -",
        "KEY short.gain 4 4 -",
        "SHIFT PRODUCE long",
        "KEY long.beta 256 256 -",
        "KEY long.gain 4 4 -",
        f"POWER REVERSE {n}",
        "EXACT shift.xv 16384 16384 -",
        "EXACT shift.value_interp 8 8 -",
        "EXACT shift.next 16384 16384 -",
        "EXACT shift.complement 8 8 -",
        f"SHIFT CONSUME {n}",
        "FF dnext 16384 16384 -",
        "FF dxv 16384 16384 -",
        "FF dvalue_interp 8 8 -",
        "SHIFT REVERSE",
        f"DEVICE LOSS {n}",
        "EXACT profile.sqrt 200704 200704 -",
        f"DEVICE ROOT {n}",
        f"DONE LINKED {n}",
    ]


TENTH = "68bc0068aa69e00e515bb969f244083ebdd3026bce7465fb6994c733faa148a1"


def verify_events(rows, end, *, first=7):
    check(first in (7, 11) and first <= end <= (10 if first == 7 else 20), "range")
    verify_sequence(rows, first, end, final=end == (10 if first == 7 else 20))


def verify_sequence(rows, first, end, *, final):
    check(1 <= first <= end <= 100, "range")
    check(
        [r for r in rows if r.lstrip().startswith("TARGET ")] == ["TARGET 1chip [0]"],
        "target",
    )
    check(
        not any(
            err in row
            for err in (
                "TT_FATAL",
                "Traceback (",
                " ERROR:",
                "signal 15:",
                "[tt-metal] signal",
            )
            for row in rows
        ),
        "runtime",
    )
    tags = (
        "BEGIN LINKED ",
        "POWER ",
        "EXP ",
        "SHIFT ",
        "KEY short.beta ",
        "KEY long.beta ",
        "KEY short.gain ",
        "KEY long.gain ",
        "EXACT shift.",
        "FF dnext ",
        "FF dxv ",
        "FF dvalue_interp ",
        "DEVICE LOSS ",
        "EXACT profile.",
        "DEVICE ROOT ",
        "DONE LINKED ",
        "EXIT ",
    )
    wanted = [line for n in range(first, end + 1) for line in markers(n)]
    if final:
        wanted.append("EXIT 0")
    check(
        [line for line in rows if line.lstrip().startswith(tags)] == wanted
        and rows[-1] == wanted[-1],
        "events",
    )


def audit(job, base, end, raw, *, first=7):
    rows = raw.read_text().splitlines()
    previous = base / "g327-next-165950/step6/result.safetensors"
    expected = SIXTH
    if first == 11:
        previous = base / "g329-shift-174212/step10/result.safetensors"
        expected = TENTH
    check(sha(previous) == expected, f"step {first - 1}")
    verify_events(rows, end, first=first)
    start = 0
    for n in range(first, end + 1):
        stop = rows.index(f"DONE LINKED {n}") + 1
        part = rows[start:stop]
        folder = job / f"step{n}"
        verify_step(part, folder, n, previous, expected)
        other = base / "g321-chain-140115" / f"step{n}"
        for key in ("forward", "front", "read", "back", "result"):
            name = key + ".safetensors"
            check((folder / name).read_bytes() == (other / name).read_bytes(), name)
        previous = folder / "result.safetensors"
        expected = sha(previous)
        print("CROSS", n, 5, expected, flush=True)
        start = stop
    print("PASS FINAL" if end == (10 if first == 7 else 20) else "PASS PREFIX", end)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("last", type=int)
    p.add_argument("raw", type=Path)
    p.add_argument("--first", choices=(7, 11), type=int, default=7)
    args = p.parse_args()
    torch.set_num_threads(1)
    audit(args.job, args.base, args.last, args.raw, first=args.first)
