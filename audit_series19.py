"""Check the archived split runs, including the actual intermediate files."""

import argparse
import hashlib
from pathlib import Path

from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
PT = HERE.parent / "p150-pytorch"
STEP = (
    "DCORE ",
    "EXACT ",
    "GRADIENT ",
    "CONTROL ",
    "PARAM ",
    "FIELD ",
    "STATE ",
    "DONE STEP ",
)


def expect(actual, expected):
    if actual != expected:
        raise ValueError(f"{actual!r} != {expected!r}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(lines, prefix):
    return [s for s in lines if s.startswith(prefix)]


def job(logs, key):
    files = [
        p
        for p in logs.glob(f"g319-{key}-*.log")
        if p.read_bytes().endswith(b"EXIT 0\n")
    ]
    expect(len(files), 1)
    path = files[0]
    lines = path.read_text().splitlines()
    expect(select(lines, "EXIT "), ["EXIT 0"])
    if any("Traceback (most recent call last)" in s for s in lines):
        raise ValueError(path)
    return path, lines


def counts(step, shapes):
    expect(len(shapes), 21)
    expect(sum(shapes.values()), 199976)
    want = {
        "output": 8192,
        "loss": 1,
        "dx": 8192,
        "initial": 200704,
        **shapes,
        "upload.w": 200704,
        "upload.g": 200704,
    }
    expect(select(step, "EXACT "), [f"EXACT {k} {s} {s} -" for k, s in want.items()])
    rows = []
    for field in "wmv":
        start = 0
        for name, size in shapes.items():
            rows.append(
                f"PARAM from_tt {field} {name} {start} {start + size} {size} {size}"
            )
            start += size
        rows.append(f"FIELD from_tt {field} 199976 199976 21 21 -")
    expect(select(step, ("FIELD ", "PARAM ")), rows)


def archived_results(logs, n, step):
    path, lines = job(logs, f"effect{n}")
    file = logs / "records" / str(n) / path.stem / "result.safetensors"
    end = lines.index(f"DONE STEP {n}") + 1
    expect(select(lines[:end], ("SOURCE ", *STEP)), select(step, ("SOURCE ", *STEP)))
    expect(select(lines, "ARCHIVE "), [f"ARCHIVE {n} {sha(file)}"])
    record = load_file(file)

    def raw(x):
        return x.contiguous().numpy().tobytes()

    for k in ("g", "dx", "w", "m", "v"):
        count = 8192 if k == "dx" else 200704
        a, b = record[k], record["cpu_" + k]
        expect((a.numel(), b.numel(), len(raw(a))), (count, count, 4 * count))
        if raw(a) != raw(b):
            raise ValueError("archive differs from CPU: " + k)
    state = hashlib.sha256(b"".join(raw(record[k]) for k in "wmv")).hexdigest()
    grad = hashlib.sha256(raw(record["g"][:199976])).hexdigest()
    expect(select(step, "STATE "), ["STATE " + state])
    expect(select(step, "GRADIENT "), [f"GRADIENT {n} 199976 {grad}"])
    if raw(record["tt_weight"][:199976]) != raw(record["rounded_weight"]):
        raise ValueError("rounded weight")
    if raw(record["tt_sqrt"][:199976]) != raw(
        record["v"][:199976].double().sqrt().float()
    ):
        raise ValueError("rounded root")
    changed = sum(
        a != b
        for a, b in zip(
            memoryview(raw(record["tt_weight"][:199976])).cast("I"),
            memoryview(raw(record["cpu_w"][:199976])).cast("I"),
            strict=True,
        )
    )
    expect(
        select(lines[end:], ("INTERCEPT ", "EFFECT ", "EXACT ")),
        [
            f"INTERCEPT {n} 21 199976",
            *(f"EXACT control.{k} 199976 199976 -" for k in ("m", "v", "sqrt", "w")),
            f"EFFECT {n} {changed} 199976",
        ],
    )
    return [
        f"RAW {path.name} {sha(path)} EXIT 0",
        *select(lines[end:], ("INTERCEPT ", "EXACT ", "EFFECT ", "ARCHIVE ")),
    ]


def audit(logs, n):
    records = logs / "records" / str(n)
    paths, data = {}, {}
    evidence = []
    for role in ("save", "front", "back", "tail", "step"):
        path, lines = job(logs, f"{role}{n}")
        paths[role] = records / path.stem
        data[role] = lines
        expect(select(lines, "TARGET "), ["TARGET 1chip [0]"])
        evidence.append(f"RAW {path.name} {sha(path)} EXIT 0")
        for row in select(lines, "FF "):
            _, key, good, size, rest = row.split(maxsplit=4)
            if key not in ("diagnostic.tt_sigmoid", "control.plain_sum"):
                expect((good, rest), (size, "-"))
    pinned = select((PT / "joined18.log").read_text().splitlines(), "HASH dcore ")[
        n - 1
    ].split()[-1]
    for role in ("save", "front"):
        file = paths[role] / "core.safetensors"
        core = load_file(file)["dcore"]
        expect(hashlib.sha256(core.numpy().tobytes()).hexdigest(), pinned)
        expect(
            select(data[role], ("HASH dcore ", "DONE JOINED ", "SAVED ")),
            [f"HASH dcore {pinned}", f"DONE JOINED {n}", f"SAVED {n} {pinned}"],
        )
    mid = sha(paths["back"] / "mid.safetensors")
    back = sha(paths["tail"] / "back.safetensors")
    expect(sha(paths["back"] / "back.safetensors"), back)
    for role, start in (
        ("back", [f"CONTINUE {n} core", f"LOADED {n} {pinned}"]),
        ("tail", [f"CONTINUE {n} middle"]),
    ):
        expect(
            select(data[role], ("CONTINUE ", "LOADED ", "MID ", "BACK ", "DONE BACK ")),
            start + [f"MID {mid}", f"BACK {back}", f"DONE BACK {n}"],
        )
    front = paths["front"] / "core.safetensors"
    step = data["step"]
    expect(
        select(step, ("SOURCE ", "DCORE ", "DONE STEP ")),
        [
            f"SOURCE core.safetensors {sha(front)}",
            f"SOURCE back.safetensors {back}",
            f"DCORE {n} {pinned}",
            f"DONE STEP {n}",
        ],
    )
    shapes = {}
    for role, file, skip in (
        ("front", "core", {"dcore", "skip", "output"}),
        ("tail", "back", {"dh"}),
    ):
        tensors = load_file(paths[role] / f"{file}.safetensors")
        for k, v in tensors.items():
            if k not in skip:
                shapes[k] = v.numel()
    shapes["attention_norm.weight"] = 128
    ordered = [r.split()[1] for r in select(step, "EXACT ")[4:-2]]
    expect(set(ordered), set(shapes))
    counts(step, {k: shapes[k] for k in ordered})
    evidence += select(data["front"], ("HASH ", "FF ", "DONE ", "SAVED "))
    for role in ("back", "tail"):
        evidence += select(
            data[role], ("CONTINUE ", "LOADED ", "FF ", "MID ", "BACK ", "DONE BACK ")
        )
    evidence += select(step, "SOURCE ")
    evidence.extend(archived_results(logs, n, step))
    return evidence, select(step, STEP)


def report(logs):
    reverse, steps = [], []
    for n in (1, 2):
        evidence, step = audit(logs, n)
        reverse.extend(evidence)
        steps.extend(step)
    return "\n".join(reverse) + "\n", "\n".join(steps) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", type=Path)
    reverse, steps = report(parser.parse_args().logs)
    expect(reverse, (PT / "reverse19.log").read_text())
    expect(steps, (HERE / "step19.log").read_text())
    print("PASS 2 cases, 12 raw logs, 12 files, 42 gradients, 126 state spans")
