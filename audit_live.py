"""Read-only replay of the archived G3 states. No TT code is imported."""

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
N = 199976
PAD = 200704
FIELDS = ("w", "m", "v")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw(v):
    return v.detach().contiguous().numpy().tobytes()


def digest(*values):
    return hashlib.sha256(b"".join(raw(v) for v in values)).hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def same(x, y, label):
    check(x.dtype == y.dtype == torch.float32 and x.shape == y.shape, label)
    check(bool(torch.isfinite(x).all()) and raw(x) == raw(y), label)


def filtered(lines, prefix):
    return [line for line in lines if line.startswith(prefix)]


def record(folder, stage):
    (file,) = folder.glob(f"g320-{stage}-*.log")
    lines = file.read_text().splitlines()
    check(lines[-1] == "EXIT 0" and filtered(lines, "EXIT ") == ["EXIT 0"], stage)
    check(not any("Traceback (most recent call last)" in s for s in lines), stage)
    return lines, folder / "records" / file.stem


def spans():
    rows = filtered((HERE / "step19.log").read_text().splitlines(), "PARAM from_tt w ")
    check(len(rows) == 42 and rows[:21] == rows[21:], "prior layout")
    items = {}
    offset = 0
    for row in rows[:21]:
        _, _, _, name, i, j, hit, count = row.split()
        check(
            name not in items
            and int(i) == offset
            and int(j) - offset == int(hit) == int(count) > 0,
            name,
        )
        items[name] = (int(i), int(j))
        offset = int(j)
    check(offset == N, "word count")
    return items


def state_hash(data):
    for name in (*FIELDS, "g"):
        x = data[name]
        check(
            x.shape == (PAD,) and x.dtype == torch.float32 and torch.isfinite(x).all(),
            name,
        )
        check(not x[N:].view(torch.int32).any(), "padding")
    return digest(*(data[k] for k in FIELDS))


def audit_step(logs, n, previous):
    combined = n == 3
    front, head = record(logs, "third" if combined else "front")
    back, tail = record(logs, "third" if combined else "back")
    step, final = record(logs, "third" if combined else "update")
    for lines in (front, back, step):
        check(filtered(lines, "PREVIOUS ") == ["PREVIOUS " + previous], "state chain")

    def get(folder, name):
        path = folder / (name + ".safetensors")
        return load_file(path), sha(path)

    first, h1 = get(head, "front")
    last, h2 = get(tail, "back")
    result, h3 = get(final, "result")
    check("FILE front.safetensors " + h1 in front and "BACK " + h2 in back, "producer")
    check("FILE result.safetensors " + h3 in step, "result hash")
    check(
        "FILE read.safetensors " + sha(tail / "read.safetensors") in back, "read hash"
    )
    check("SOURCE back.safetensors " + h2 in step, "tail input")
    if not combined:
        for rows in (back, step):
            check("SOURCE front.safetensors " + h1 in rows, "front input")
    else:
        check(
            "DONE CONNECTED 3" in step and "FF core.bridge 16384 16384 -" in step,
            "bridge",
        )
    dc = digest(first["dcore"])
    check("HASH dcore " + dc in front and f"DCORE {n} {dc}" in back, "dcore")
    for role in ("third",) if combined else ("cores", "coupled"):
        lines, folder = record(logs, role)
        data, fp = get(folder, "cores")
        cores = digest(data["cores"])
        check(
            "FILE cores.safetensors " + fp in lines
            and f"UPDATED_CORE {n} {cores}" in lines,
            "core file",
        )
        check("HASH cores " + cores in front, "core equality")
    for key in (*FIELDS, "g", "dx", "out", "loss"):
        same(result[key], result["cpu_" + key], key)
    check(
        result["dx"].numel() == result["out"].numel() == 8192
        and result["loss"].ndim == 0,
        "dimensions",
    )
    same(first["output"].squeeze(1), result["out"], "output")
    layout = spans()
    names = set(layout) - {"attention_norm.weight"}
    check(not (first.keys() & last.keys()), "duplicate fields")
    check(
        (first.keys() | last.keys()) == names | {"dcore", "skip", "output", "dh"},
        "gradient set",
    )
    merged = first | last
    expected = []
    for key, (i, j) in layout.items():
        if key in names:
            same(merged[key].flatten(), result["g"][i:j], key)
        expected.append(f"EXACT {key} {j - i} {j - i} -")
    check(filtered(step, "EXACT ")[-21:] == expected, "gradient rows")
    rows = []
    for field in FIELDS:
        for name, (i, j) in layout.items():
            rows.append(f"PARAM live{n} {field} {name} {i} {j} {j - i} {j - i}")
        rows.append(f"FIELD live{n} {field} {N} {N} 21 21 -")
    check(filtered(step, ("PARAM ", "FIELD ")) == rows, "state spans")
    state = state_hash(result)
    check(filtered(step, "STATE ") == [f"STATE {n} {state}"], "state")
    sig = digest(*(result[k] for k in ("loss", "g", *FIELDS)))
    match = f"MATCH {n} {result['loss'].view(torch.int32).item():08x} {N} {sig}"
    check(filtered(step, "MATCH ") == [match], "match")
    check(
        (HERE / "series16.log").read_text().splitlines()[n - 1] == match,
        "independent trace",
    )
    replay, directory = record(logs, "thirdloss" if combined else "replay")
    check(filtered(replay, "PREVIOUS ") == ["PREVIOUS " + previous], "replay state")
    check(
        filtered(replay, "SOURCE ")
        == ["SOURCE front.safetensors " + h1, "SOURCE back.safetensors " + h2],
        "replay inputs",
    )
    check(filtered(replay, "DEVICE LOSS ") == [f"DEVICE LOSS {n}"], "MSE path")
    check(
        filtered(replay, "MATCH ") == [match]
        and filtered(replay, ("PARAM ", "FIELD ")) == rows,
        "replay comparisons",
    )
    check(
        "FILE result.safetensors " + h3 in replay
        and sha(directory / "result.safetensors") == h3,
        "replay bytes",
    )
    print("LIVE", n, N, "dx", 8192, "state", 3 * N, "loss", result["loss"].item(), sig)
    return state


def audit(logs, through, prior=None):
    initial = (
        prior or logs.parent / "series19"
    ) / "records/1/g319-effect1-130159/result.safetensors"
    original = load_file(initial)
    state = state_hash(original)
    check(
        "STATE " + state
        == filtered((HERE / "step19.log").read_text().splitlines(), "STATE ")[0],
        "initial",
    )
    for n in range(2, through + 1):
        state = audit_step(logs, n, state)
    print("PASS through", through)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", type=Path)
    ap.add_argument("--through", type=int, choices=(2, 3), default=3)
    ap.add_argument("--prior", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    audit(args.logs, args.through, args.prior)
