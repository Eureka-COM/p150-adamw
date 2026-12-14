"""Independent archive replay audit. A checked prefix is not a completed run."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_constants import marker
from audit_live import FIELDS, HERE, check, digest, sha, state_hash

INITIAL = "48b1b016eac0fd3d7f58ecfebfdfe4b04de801c7b143110fdead49d418138392"
WEIGHTS = "e103a9b8e571f58e2b002e8b38b1e4cbdb626c0c891beb68bfcd35be965cff86"


def inputs(n, first, before):
    mode = "upload" if n == first else "carry"
    return [
        *(f"EXACT {mode}.{k} 200704 200704 -" for k in FIELDS),
        f"ADAM INPUT {n} {mode} {before}",
    ]


def verify_states(rows, n, first, before, after, enabled):
    tags = ("ADAM ", "EXACT carry.")
    if not enabled:
        check(not any(r.lstrip().startswith(tags) for r in rows), "unexpected carry")
        return
    expected = [
        *inputs(n, first, before),
        "EXACT packed.g 200704 200704 -",
        "EXACT profile.sqrt 200704 200704 -",
        f"ADAM OUTPUT {n} {after}",
        f"DEVICE ROOT {n}",
    ]
    tags += ("EXACT upload.", "EXACT packed.", "EXACT profile.", "DEVICE ROOT")
    check(
        [r for r in rows if r.lstrip().startswith(tags)] == expected, "state sequence"
    )


def events(records, n):
    a, b = records[2 * n - 2 : 2 * n]
    check(a.startswith(f"MATCH {n} ") and b.startswith(f"STATE {n} "), "index")
    return a, b.split()[-1]


def trace(base, count):
    digests = [
        "18fa9de33261db6f9ebada83d337895189593db68884ff2ebebd6f4e03d2896e",
        "fff88814cabcbad8248fbf1de0cedc6f22db9631c6f10c16a82a5e6123cc423a",
    ]
    digests.extend(
        row.split()[2]
        for row in (HERE.parent / "p150-distributed/cpu23.tsv").read_text().splitlines()
    )
    records = (HERE / "cpu22.log").read_text().splitlines()
    before = INITIAL
    for n in range(1, count + 1):
        job = "g328-grid-171647" if n <= 2 else "g323-cpu-152810"
        f = base / job / f"step{n}" / "result.safetensors"
        check(sha(f) == digests[n - 1], "fixture digest")
        val = load_file(f)
        match, after = events(records, n)
        check(
            state_hash(val) == after
            and digest(val["loss"], val["g"], *(val[k] for k in FIELDS))
            == match.split()[-1],
            "archive",
        )
        yield [
            f"FIXTURE {n} {digests[n - 1]}",
            *inputs(n, 1, before),
            "EXACT packed.g 200704 200704 -",
            f"GRAD PACK {n} 13 21 199976 200704 {digest(val['g'])}",
            "EXACT profile.sqrt 200704 200704 -",
            f"ADAM OUTPUT {n} {after}",
            f"DEVICE ROOT {n}",
            *(f"EXACT replay.{k} 200704 200704 -" for k in FIELDS),
            match,
            f"REPLAY STATE {n} {after}",
        ]
        before = after


def audit(base, raw, snapshot=None, *, device_constants=False):
    data = raw.read_bytes()
    if snapshot is not None:
        partial = snapshot.read_bytes()
        check(partial.endswith(b"\n") and data.startswith(partial), "prefix")
        data = partial
    rows = data.decode().splitlines()
    check(
        not any(
            any(
                tag in r for tag in ("Traceback (", "TT_FATAL", " ERROR:", "signal 15:")
            )
            for r in rows
        ),
        "runtime",
    )
    start = rows.index("TARGET 1chip [0]")
    check(
        not any(
            r.lstrip().startswith(
                (
                    "TARGET ",
                    "FIXTURE ",
                    "EXACT ",
                    "ADAM ",
                    "GRAD ",
                    "REPLAY ",
                    "MATCH ",
                    "EXIT ",
                    "INITIAL ",
                )
            )
            for r in rows[:start]
        ),
        "early markers",
    )
    count = sum(r.startswith("REPLAY STATE ") for r in rows)
    check(1 <= count <= 100, "length")
    sequence = ["TARGET 1chip [0]", "INITIAL " + WEIGHTS]
    check(
        sum(r.lstrip().startswith("SCALARS") for r in rows)
        == (count if device_constants else 0),
        "scalar count",
    )
    for n, part in enumerate(trace(base, count), 1):
        if device_constants:
            i = part.index("EXACT profile.sqrt 200704 200704 -")
            part = [*part[:i], marker(n), *part[i:]]
        sequence.extend(part)
    if snapshot is None:
        check(
            count == 100
            and rows[-1] == "EXIT 0"
            and sum(r.lstrip().startswith("EXIT ") for r in rows) == 1,
            "exit",
        )
        sequence.append("PASS PACK REPLAY 100")
        check(
            not any(
                r.lstrip().startswith(
                    (
                        "TARGET ",
                        "FIXTURE ",
                        "EXACT ",
                        "ADAM ",
                        "GRAD ",
                        "REPLAY ",
                        "MATCH ",
                        "INITIAL ",
                        "PASS ",
                    )
                )
                for r in rows[start + len(sequence) :]
            ),
            "extra events",
        )
    else:
        check(start + len(sequence) == len(rows) and count < 100, "prefix length")
    check(rows[start : start + len(sequence)] == sequence, "replay transcript")
    print(
        "PACK REPLAY",
        "FINAL" if snapshot is None else "PREFIX",
        count,
        "grad",
        count * 199976,
        "wmv",
        count * 599928,
        "carried",
        count - 1,
        "bytes",
        (count - 1) * 3 * 200704 * 4,
    )
    print("LAST", sequence[-1 if snapshot else -2])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("raw", type=Path)
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--device-constants", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    audit(a.base, a.raw, a.snapshot, device_constants=a.device_constants)
