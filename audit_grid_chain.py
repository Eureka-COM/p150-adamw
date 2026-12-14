"""Verify a first-to-last grid run or an explicitly marked completed prefix."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_linked import verify_step
from audit_live import FIELDS, HERE, check, digest, filtered, same, sha, state_hash


def verify_projection(rows, n):
    expected = [
        f"PROJECTION SPLIT {n}",
        "EXP GRID 128",
        "KEY short.packed 8192 8192 -",
        "KEY long.packed 8192 8192 -",
        f"PROJECTION MERGE {n}",
        "FF core.bridge 16384 16384 -",
        f"PROJECTION CONSUME {n}",
        f"POWER REVERSE {n}",
        "BANDWIDTH DEVICE 1 8",
        *[f"FF dbandwidth_{k} 8 8 -" for k in ("bias", "scale", "exponent")],
    ]
    tags = (
        "PROJECTION",
        "KEY short.packed",
        "KEY long.packed",
        "FF core.bridge",
        "POWER REVERSE",
        "BANDWIDTH",
        "FF dbandwidth",
        "EXP GRID",
    )
    check(
        [r for r in rows if r.lstrip().startswith(tags)] == expected,
        "packed projection order",
    )


def sections(
    lines,
    count,
    prefix,
    *,
    device_root=False,
    device_power=False,
    device_shift=False,
    device_mask=False,
    device_projection=False,
):
    check(1 <= count <= 100, "range")
    check(filtered(lines, "TARGET ") == ["TARGET 1chip [0]"], "route")
    check(
        not any(
            "Traceback (" in l
            or "TT_FATAL" in l
            or " ERROR:" in l
            or "signal 15:" in l
            or l.lstrip() != l
            and l.lstrip().startswith(
                (
                    "DEVICE ROOT ",
                    "EXACT profile.",
                    "BEGIN ",
                    "DONE ",
                    "MATCH ",
                    "SOURCE ",
                    "EXIT ",
                    "INITIAL ",
                    "EXP ",
                )
            )
            for l in lines
        ),
        "corrupt execution",
    )
    check(
        filtered(lines, "DONE LINKED ")
        == [f"DONE LINKED {n}" for n in range(1, count + 1)],
        "sequence",
    )
    if prefix:
        check(
            not filtered(lines, "EXIT ") and lines[-1] == f"DONE LINKED {count}",
            "prefix boundary",
        )
    else:
        check(filtered(lines, "EXIT ") == ["EXIT 0"] and lines[-1] == "EXIT 0", "exit")
    check(
        filtered(lines, "BEGIN LINKED ")
        == [f"BEGIN LINKED {n}" for n in range(1, count + 1)],
        "starts",
    )
    check(
        len(filtered(lines, "EXP ")) == count
        and len(filtered(lines, "MATCH ")) == 2 * count - 1,
        "extra events",
    )
    check(
        filtered(lines, "DEVICE ROOT ")
        == ([f"DEVICE ROOT {n}" for n in range(1, count + 1)] if device_root else []),
        "profile mode",
    )
    check(
        len(filtered(lines, "EXACT profile.")) == (count if device_root else 0),
        "root comparisons",
    )
    check(not device_power or device_root, "power requires root")

    check(not device_shift or device_power, "shift requires power")
    check(not device_projection or device_mask, "projected route needs masks")
    check(
        sum(r.lstrip().startswith("PROJECTION") for r in lines)
        == (3 * count if device_projection else 0),
        "projection count",
    )
    check(not device_mask or device_shift, "mask needs shift")
    check(
        len([l for l in lines if l.lstrip().startswith("VISIBILITY")])
        == (4 * count if device_mask else 0),
        "mask count",
    )
    tags = ("SHIFT ", "EXACT shift.", "FF dnext ", "FF dxv ", "FF dvalue_interp ")
    if device_shift:
        from audit_shift import markers

        expected = [event for n in range(1, count + 1) for event in markers(n)]
        tracked = tags + (
            "BEGIN LINKED ",
            "DONE LINKED ",
            "POWER ",
            "EXP ",
            "DEVICE LOSS ",
            "EXACT profile.",
            "DEVICE ROOT ",
            "KEY short.beta ",
            "KEY long.beta ",
            "KEY short.gain ",
            "KEY long.gain ",
        )
        check(
            [line for line in lines if line.lstrip().startswith(tracked)] == expected,
            "shift order",
        )
    else:
        check(
            not any(
                line.lstrip().startswith(("SHIFT ", "EXACT shift.")) for line in lines
            ),
            "unexpected shift",
        )

    def power_events(seq):
        return [
            l
            for l in seq
            if l.lstrip().startswith("POWER ")
            or (
                l.lstrip().startswith("KEY ")
                and any(k in l for k in (".beta ", ".gain "))
            )
        ]

    check(
        len(power_events(lines)) == (6 * count if device_power else 0), "power events"
    )
    start = 0
    for n in range(1, count + 1):
        end = lines.index(f"DONE LINKED {n}") + 1
        part = lines[start:end]
        if device_projection:
            verify_projection(part, n)
        if device_mask:
            wanted = [
                "VISIBILITY counts 512",
                f"POWER FORWARD {n}",
                "VISIBILITY forward short",
                "KEY short.probability 16384 16384 -",
                "VISIBILITY forward long",
                "KEY long.probability 16384 16384 -",
                f"POWER REVERSE {n}",
                "FF ds 32768 32768 -",
                "VISIBILITY reverse",
                "FF dq 16384 16384 -",
            ]
            check(
                [
                    l
                    for l in part
                    if l.lstrip().startswith("VISIBILITY") or l.strip() in wanted
                ]
                == wanted,
                "mask order",
            )
        (window,) = filtered(part, "WINDOW FORWARD ")
        check(
            filtered(
                part,
                (
                    "BEGIN LINKED ",
                    "EXP ",
                    "DOT scan.",
                    "WINDOW ",
                    "FF dlog ",
                    "DONE LINKED ",
                ),
            )
            == [
                f"BEGIN LINKED {n}",
                "EXP GRID 128",
                "DOT scan.forward 32 32",
                window,
                "DOT scan.du 32 32",
                "DOT scan.da 32 32",
                "FF dlog 768 768 -",
                "WINDOW REVERSE",
                f"DONE LINKED {n}",
            ],
            "grid execution",
        )
        if device_power:
            expected = [
                f"POWER FORWARD {n}",
                "KEY short.beta 256 256 -",
                "KEY short.gain 4 4 -",
                "KEY long.beta 256 256 -",
                "KEY long.gain 4 4 -",
                f"POWER REVERSE {n}",
            ]
            check(
                power_events(part) == expected
                and part.index(f"BEGIN LINKED {n}")
                < part.index(expected[0])
                < part.index("EXP GRID 128")
                < part.index(expected[1])
                and part.index(expected[-1]) < part.index(f"DEVICE ROOT {n}"),
                "power order",
            )
        if device_root:
            check(
                filtered(
                    part,
                    (
                        "DEVICE LOSS ",
                        "EXACT profile.",
                        "DEVICE ROOT ",
                        "DONE LIVE UPDATE ",
                    ),
                )
                == [
                    f"DEVICE LOSS {n}",
                    "EXACT profile.sqrt 200704 200704 -",
                    f"DEVICE ROOT {n}",
                    f"DONE LIVE UPDATE {n}",
                ],
                "profile ordering",
            )
        yield n, part
        start = end


def audit(
    folder,
    base,
    count,
    prefix=False,
    *,
    device_root=False,
    device_power=False,
    device_shift=False,
    device_mask=False,
    device_projection=False,
):
    earlier = base / "series19/records/1/g319-effect1-130159/result.safetensors"
    check(
        sha(earlier)
        == "39213d29934606b89b940265d7400f5d36118f8c2aca1be4315afaf41e0a6eb0",
        "historical first step",
    )
    ref = load_file(earlier)
    gold = [
        json.loads(l)
        for l in (HERE.parent / "p150-distributed/gold23.jsonl")
        .read_text()
        .splitlines()
    ]
    lines = (folder / "raw.log").read_text().splitlines()
    previous = expected = None
    for n, part in sections(
        lines,
        count,
        prefix,
        device_root=device_root,
        device_power=device_power,
        device_shift=device_shift,
        device_mask=device_mask,
        device_projection=device_projection,
    ):
        path = folder / f"step{n}"
        verify_step(part, path, n, previous, expected)
        previous = path / "result.safetensors"
        expected = sha(previous)
        data = load_file(previous)
        witness = gold[n - 1]
        check(witness["n"] == n and state_hash(data) == witness["state"], "CPU state")
        check(
            digest(data["loss"], data["g"], *(data[k] for k in FIELDS))
            == witness["match"],
            "CPU record",
        )
        for key in ("out", "dx"):
            check(digest(data[key]) == witness[key], key)
        if n == 1:
            check(
                filtered(part, "INITIAL ") == ["INITIAL " + digest(ref["initial"])],
                "initial",
            )
            for k in ("dx", "g", *FIELDS):
                same(ref[k], data[k], k)
        print("GRID CHECKED", n, expected, flush=True)
    print("PASS PREFIX" if prefix else "PASS FINAL", count)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("count", type=int)
    p.add_argument("--prefix", action="store_true")
    p.add_argument("--device-root", action="store_true")
    p.add_argument("--device-power", action="store_true")
    p.add_argument("--device-shift", action="store_true")
    p.add_argument("--device-mask", action="store_true")
    p.add_argument("--device-projection", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    audit(
        args.folder,
        args.base,
        args.count,
        args.prefix,
        device_root=args.device_root,
        device_power=args.device_power,
        device_shift=args.device_shift,
        device_mask=args.device_mask,
        device_projection=args.device_projection,
    )
