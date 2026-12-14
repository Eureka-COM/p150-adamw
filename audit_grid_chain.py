"""Verify a first-to-last grid run or an explicitly marked completed prefix."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_constants import marker
from audit_linked import verify_step
from audit_live import FIELDS, HERE, check, digest, filtered, same, sha, state_hash
from audit_packed import INITIAL, verify_states
from audit_weights import verify_weights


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


def verify_dcore(rows, n, enabled):
    markers = [r for r in rows if r.lstrip().startswith(("DCORE STORE", "DCORE TAKE"))]
    if not enabled:
        check(not markers, "unexpected dcore handoff")
        return
    hashes = filtered(rows, "HASH dcore ")
    check(len(hashes) == 1, "dcore hash")
    tags = ("HASH dcore", "DONE JOINED", "DCORE", "FF dcore", "DONE LIVE BACK")
    check(
        [r for r in rows if r.lstrip().startswith(tags)]
        == [
            hashes[0],
            f"DONE JOINED {n}",
            f"DCORE STORE {n}",
            f"DCORE {n} " + hashes[0].split()[-1],
            f"DCORE TAKE {n}",
            "FF dcore 16384 16384 -",
            f"DONE LIVE BACK {n}",
        ],
        "dcore handoff",
    )


def verify_pack(rows, n, path, enabled):
    tags = ("GRAD PACK", "EXACT packed.", "EXACT upload.g")
    markers = [r for r in rows if r.lstrip().startswith(tags)]
    if not enabled:
        check(
            all(r.startswith("EXACT upload.g ") for r in markers),
            "unexpected gradient pack",
        )
        return
    g = load_file(path / "result.safetensors")["g"]
    check(
        g.shape == (200704,)
        and g.dtype == torch.float32
        and torch.isfinite(g).all()
        and not g[199976:].view(torch.int32).any(),
        "packed gradient",
    )
    expect = [
        f"DEVICE LOSS {n}",
        "EXACT installed 200704 200704 -",
        "EXACT packed.g 200704 200704 -",
        f"GRAD PACK {n} 13 21 199976 200704 {digest(g)}",
        f"DEVICE ROOT {n}",
    ]
    check(
        [
            r
            for r in rows
            if r.lstrip().startswith(
                tags + ("DEVICE LOSS", "EXACT installed", "DEVICE ROOT")
            )
        ]
        == expect,
        "gradient path",
    )


def verify_layer(rows, n, path, enabled):
    count = sum(r.lstrip().startswith("LAYER") for r in rows)
    if not enabled:
        check(not count, "unexpected layer transfers")
        return
    hashes = filtered(rows, f"LAYER NORMALIZED {n} ")
    check(count == 9 and len(hashes) == 1, "layer inventory")
    h = hashes[0].split()[-1]
    check(
        len(h) == 64 and all(c in "0123456789abcdef" for c in h), "normalization digest"
    )
    front = load_file(path / "front.safetensors")
    back = load_file(path / "back.safetensors")
    fields = {"skip": front["skip"], "output": front["output"], "dh": back["dh"]}
    for v in fields.values():
        check(
            v.shape == (1, 1, 64, 128)
            and v.dtype == torch.float32
            and torch.isfinite(v).all(),
            "layer geometry",
        )
    expected = [
        "EXACT normalization 8192 8192 -",
        f"LAYER STORE {n} h",
        f"LAYER NORMALIZED {n} {h}",
        "FF dresidual 8192 8192 -",
        f"LAYER STORE {n} output",
        f"LAYER STORE {n} skip",
        f"DONE FFN {n}",
        f"DCORE TAKE {n}",
        f"LAYER TAKE {n} h {h}",
        "FF dh 8192 8192 -",
        f"LAYER STORE {n} dh",
        f"DONE LIVE BACK {n}",
        *[f"LAYER TAKE {n} {k} " + digest(fields[k]) for k in ("dh", "skip", "output")],
        f"DEVICE LOSS {n}",
    ]
    tags = (
        "LAYER",
        "EXACT normalization ",
        "FF dresidual ",
        "DONE FFN ",
        "DCORE TAKE ",
        "FF dh ",
        "DONE LIVE BACK ",
        "DEVICE LOSS ",
    )
    check(
        [r for r in rows if r.lstrip().startswith(tags)] == expected, "layer sequence"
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
    device_dcore=False,
    device_layer=False,
    device_grad=False,
    first=1,
):
    check(1 <= first <= count <= 100, "range")
    length = count - first + 1
    check(filtered(lines, "TARGET ") == ["TARGET 1chip [0]"], "route")
    check(
        not any(
            "Traceback (" in l
            or "TT_FATAL" in l
            or " ERROR:" in l
            or "signal 15:" in l
            or "[tt-metal] signal" in l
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
        == [f"DONE LINKED {n}" for n in range(first, count + 1)],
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
        == [f"BEGIN LINKED {n}" for n in range(first, count + 1)],
        "starts",
    )
    check(
        len(filtered(lines, "EXP ")) == length
        and len(filtered(lines, "MATCH ")) == 2 * length - int(first == 1),
        "extra events",
    )
    check(
        filtered(lines, "DEVICE ROOT ")
        == (
            [f"DEVICE ROOT {n}" for n in range(first, count + 1)] if device_root else []
        ),
        "profile mode",
    )
    check(
        len(filtered(lines, "EXACT profile.")) == (length if device_root else 0),
        "root comparisons",
    )
    check(not device_power or device_root, "power requires root")

    check(not device_shift or device_power, "shift requires power")
    check(not device_projection or device_mask, "projected route needs masks")
    check(
        sum(r.lstrip().startswith("PROJECTION") for r in lines)
        == (3 * length if device_projection else 0),
        "projection count",
    )
    check(not device_grad or device_layer, "gradients require layer")
    check(
        sum(r.lstrip().startswith(("GRAD PACK", "EXACT packed.")) for r in lines)
        == (2 * length if device_grad else 0),
        "gradient marker count",
    )
    check(not device_layer or device_dcore, "layer requires dcore")
    check(
        sum(r.lstrip().startswith("LAYER") for r in lines)
        == (9 * length if device_layer else 0),
        "layer count",
    )
    check(not device_dcore or device_projection, "dcore requires projection")
    check(
        sum(r.lstrip().startswith(("DCORE STORE", "DCORE TAKE")) for r in lines)
        == (2 * length if device_dcore else 0),
        "dcore handoff count",
    )
    check(not device_mask or device_shift, "mask needs shift")
    check(
        len([l for l in lines if l.lstrip().startswith("VISIBILITY")])
        == (4 * length if device_mask else 0),
        "mask count",
    )
    tags = ("SHIFT ", "EXACT shift.", "FF dnext ", "FF dxv ", "FF dvalue_interp ")
    if device_shift:
        from audit_shift import markers

        expected = [event for n in range(first, count + 1) for event in markers(n)]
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
        len(power_events(lines)) == (6 * length if device_power else 0), "power events"
    )
    start = 0
    for n in range(first, count + 1):
        end = lines.index(f"DONE LINKED {n}") + 1
        part = lines[start:end]
        verify_dcore(part, n, device_dcore)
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


def check_predecessor(first, previous, stamp):
    if first == 1:
        check(previous is None and stamp is None, "unexpected predecessor")
        return
    check(
        2 <= first <= 100 and previous is not None and stamp is not None,
        "missing predecessor",
    )
    check(
        previous.name == "result.safetensors" and sha(previous) == stamp,
        "wrong restart file",
    )
    rows = (HERE / "cpu22.log").read_text().splitlines()
    saved = load_file(previous)
    n = first - 1
    check(rows[2 * n - 1] == f"STATE {n} " + state_hash(saved), "previous state")
    check(
        rows[2 * n - 2].split()[-1]
        == digest(saved["loss"], saved["g"], *(saved[k] for k in FIELDS)),
        "previous gradients",
    )


def transfer_records(path):
    """Lock independent CPU witnesses to this exact G3 model and batch sequence."""
    import hashlib

    data = path.read_bytes()
    check(
        hashlib.sha256(data).hexdigest()
        == "a7e168f75159e6f1b0341c47711c34eecac208cff9eb315a4314b930fc849bc6",
        "CPU transfer reference",
    )
    keys = ("h", "dh", "output", "skip", "dcore")
    rows = data.decode("ascii").splitlines()
    check(len(rows) == 500, "CPU inventory")
    result = {}
    for i, row in enumerate(rows):
        n, key = i // 5 + 1, keys[i % 5]
        size = 16384 if key == "dcore" else 8192
        check(row.startswith(f"REBUILT {n} {key} {size} "), "CPU order")
        result[n, key] = row.split()[-1]
    return result


def check_transfers(lines, first, count, ref):
    check(1 <= first <= count <= 100, "transfer range")
    tags = ("LAYER NORMALIZED", "HASH dcore", "DCORE ", "LAYER TAKE")
    expected = []
    for n in range(first, count + 1):
        expected.extend(
            (
                f"LAYER NORMALIZED {n} " + ref[n, "h"],
                "HASH dcore " + ref[n, "dcore"],
                f"DCORE STORE {n}",
                f"DCORE {n} " + ref[n, "dcore"],
                f"DCORE TAKE {n}",
                *(
                    f"LAYER TAKE {n} {k} " + ref[n, k]
                    for k in ("h", "dh", "skip", "output")
                ),
            )
        )
    check(
        [row for row in lines if row.lstrip().startswith(tags)] == expected,
        "CPU handoff mismatch",
    )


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
    device_dcore=False,
    device_layer=False,
    device_grad=False,
    device_states=False,
    device_weights=False,
    device_constants=False,
    cpu_transfers=False,
    fill=None,
    first=1,
    previous=None,
    expected=None,
    snapshot=None,
):
    check_predecessor(first, previous, expected)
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
    raw = (folder / "raw.log").read_bytes()
    if snapshot is not None:
        data = snapshot.read_bytes()
        check(prefix and data.endswith(b"\n") and raw.startswith(data), "raw prefix")
        raw = data
    lines = raw.decode().splitlines()
    if fill is not None:
        from audit_fill import locked_trace, validate

        check(
            device_weights and device_constants and cpu_transfers,
            "incomplete fill verification",
        )
        validate(lines, first, count, fill, locked_trace(HERE / "fills44.tsv"))
    else:
        check(
            not any(r.lstrip().startswith("FILL") for r in lines),
            "unexpected device fill",
        )
    if cpu_transfers:
        check(
            device_layer and device_dcore,
            "CPU witnesses require complete layer handoff",
        )
        check_transfers(lines, first, count, transfer_records(HERE / "transfers43.log"))
    check(not device_states or device_grad, "state carry requires gradients")
    check(not device_constants or device_root, "scalar route")
    check(
        [r for r in lines if r.lstrip().startswith("SCALARS")]
        == ([marker(n) for n in range(first, count + 1)] if device_constants else []),
        "scalar stream",
    )
    check(not device_weights or device_states, "weights require carry")
    check(
        sum(r.lstrip().startswith("WEIGHTS") for r in lines)
        == (16 * (count - first + 1) if device_weights else 0),
        "weight markers",
    )
    check(
        sum(r.lstrip().startswith("ADAM ") for r in lines)
        == (2 * (count - first + 1) if device_states else 0),
        "state markers",
    )
    for n, part in sections(
        lines,
        count,
        prefix,
        first=first,
        device_root=device_root,
        device_power=device_power,
        device_shift=device_shift,
        device_mask=device_mask,
        device_projection=device_projection,
        device_dcore=device_dcore,
        device_layer=device_layer,
        device_grad=device_grad,
    ):
        path = folder / f"step{n}"
        verify_step(part, path, n, previous, expected)
        verify_layer(part, n, path, device_layer)
        verify_pack(part, n, path, device_grad)
        if device_constants:
            idx = part.index(marker(n))
            check(
                part[idx + 1] == "EXACT profile.sqrt 200704 200704 -"
                and part[idx - 1].startswith(("GRAD PACK ", "EXACT upload.g ")),
                "scalar position",
            )
        if device_weights:
            verify_weights(
                part, n, first, ref["initial"] if n == 1 else load_file(previous)["w"]
            )
        previous = path / "result.safetensors"
        expected = sha(previous)
        data = load_file(previous)
        before = INITIAL if n == 1 else gold[n - 2]["state"]
        witness = gold[n - 1]
        verify_states(part, n, first, before, witness["state"], device_states)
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
    if cpu_transfers:
        print(
            "CPU HANDOFF",
            first,
            count,
            5 * (count - first + 1),
            49152 * (count - first + 1),
        )
    print("PASS PREFIX" if prefix else "PASS FINAL", count)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("count", type=int)
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--previous", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--prefix", action="store_true")
    p.add_argument("--device-root", action="store_true")
    p.add_argument("--device-power", action="store_true")
    p.add_argument("--device-shift", action="store_true")
    p.add_argument("--device-mask", action="store_true")
    p.add_argument("--device-projection", action="store_true")
    p.add_argument("--device-dcore", action="store_true")
    p.add_argument("--device-layer", action="store_true")
    p.add_argument("--device-grad", action="store_true")
    p.add_argument("--device-states", action="store_true")
    p.add_argument("--device-weights", action="store_true")
    p.add_argument("--device-constants", action="store_true")
    p.add_argument(
        "--cpu-transfers",
        action="store_true",
        help="Require all five independent CPU witnesses for each layer handoff",
    )
    p.add_argument("--fill", choices=("host", "device"))
    args = p.parse_args()
    torch.set_num_threads(1)
    audit(
        args.folder,
        args.base,
        args.count,
        args.prefix,
        first=args.first,
        previous=args.previous,
        expected=args.sha256,
        snapshot=args.snapshot,
        device_root=args.device_root,
        device_power=args.device_power,
        device_shift=args.device_shift,
        device_mask=args.device_mask,
        device_dcore=args.device_dcore,
        device_layer=args.device_layer,
        device_grad=args.device_grad,
        device_states=args.device_states,
        device_weights=args.device_weights,
        device_constants=args.device_constants,
        cpu_transfers=args.cpu_transfers,
        fill=args.fill,
        device_projection=args.device_projection,
    )
