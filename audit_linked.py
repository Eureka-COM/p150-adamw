"""Offline series 21 verifier. No simulator, training model or TT implementation imported."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_live import (
    FIELDS,
    HERE,
    N,
    check,
    digest,
    filtered,
    same,
    sha,
    spans,
    state_hash,
)

WIDTH = {"p": 64, "rg": 1, "read": 32, "k": 32, "q": 32, "v": 32, "state": 32}
ARCHIVE = {
    2: (
        "g320-update-132359",
        "fff88814cabcbad8248fbf1de0cedc6f22db9631c6f10c16a82a5e6123cc423a",
    ),
    3: (
        "g320-third-132553",
        "1d99f505e23ec26a43220fd0b970a7ccff3f691b291cd17eb1488e36ca2d26ac",
    ),
}


def record(logs, role):
    (path,) = logs.glob(f"g321-{role}-*.log")
    lines = path.read_text().splitlines()
    check(lines[-1] == "EXIT 0" and filtered(lines, "EXIT ") == ["EXIT 0"], role)
    check(not any("Traceback (most recent call last)" in row for row in lines), role)
    return lines, logs / "records" / path.stem


def forward(lines, data):
    check(data.keys() == set(WIDTH) | {"cores"}, "forward inventory")
    for name, w in WIDTH.items():
        x = data[name]
        check(
            x.shape == (1, 8, 64, w)
            and x.dtype == torch.float32
            and torch.isfinite(x).all(),
            name,
        )
    sig = digest(*(data[k] for k in WIDTH))
    for stage in ("produce", "consume"):
        check(
            filtered(lines, f"EXACT {stage}.")
            == [f"EXACT {stage}.{k} {512 * w} {512 * w} -" for k, w in WIDTH.items()],
            stage,
        )
    check(
        filtered(lines, "RESIDENT ")
        == [f"RESIDENT {stage} {sig}" for stage in ("produce", "consume")],
        "resident",
    )
    check(
        filtered(lines, "HASH cores ") == ["HASH cores " + digest(data["cores"])],
        "cores",
    )
    check(
        data["cores"].shape == (1, 2, 64, 128) and torch.isfinite(data["cores"]).all(),
        "core shape",
    )
    check("FF core.bridge 16384 16384 -" in lines, "forward output")
    return sig


def step(logs, prior, n):
    lines, path = record(logs, {3: "three", 4: "four"}[n])
    old, expected = ARCHIVE[n - 1]
    previous = prior / "records" / old / "result.safetensors"
    verify_step(lines, path, n, previous, expected)


def verify_step(lines, path, n, previous, expected):
    if n == 1:
        check(previous is None and expected is None, "unexpected predecessor")
        check(not filtered(lines, "PREVIOUS "), "unexpected prior state")
        check(
            filtered(lines, "INITIAL ")
            == [
                "INITIAL e103a9b8e571f58e2b002e8b38b1e4cbdb626c0c891beb68bfcd35be965cff86"
            ],
            "initial weights",
        )
    else:
        check(sha(previous) == expected, "prior file")
        prev = state_hash(load_file(previous))
        check(filtered(lines, "PREVIOUS ") == ["PREVIOUS " + prev], "prior state")
        check(not filtered(lines, "INITIAL "), "unexpected reset")

    def get(name):
        file = path / (name + ".safetensors")
        marker = "BACK " if name == "back" else "FILE " + file.name + " "
        check(filtered(lines, marker) == [marker + sha(file)], name)
        return load_file(file)

    sig = forward(lines, get("forward"))
    first, last = get("front"), get("back")
    get("read")
    result = get("result")
    check(
        filtered(lines, "SOURCE ")
        == [
            *(["SOURCE result.safetensors " + expected] if n > 1 else []),
            "SOURCE back.safetensors " + sha(path / "back.safetensors"),
        ],
        "inputs",
    )
    sequence = [
        f"BEGIN LINKED {n}",
        "RESIDENT produce " + sig,
        f"DONE JOINED {n}",
        "RESIDENT consume " + sig,
        f"DONE LIVE BACK {n}",
        f"DEVICE LOSS {n}",
        f"DONE LIVE UPDATE {n}",
        f"DONE LINKED {n}",
    ]
    check([l for l in lines if l in sequence] == sequence, "ordering")
    dc = digest(first["dcore"])
    check("HASH dcore " + dc in lines and f"DCORE {n} {dc}" in lines, "dcore")
    for k in (*FIELDS, "g", "loss", "out", "dx"):
        same(result[k], result["cpu_" + k], k)
    same(first["output"].squeeze(1), result["out"], "output")
    check(
        result["out"].shape == result["dx"].shape == (1, 64, 128)
        and result["loss"].ndim == 0,
        "shapes",
    )
    layout = spans()
    names = set(layout) - {"attention_norm.weight"}
    check(
        not first.keys() & last.keys()
        and first.keys() | last.keys() == names | {"output", "skip", "dcore", "dh"},
        "inventory",
    )
    for k in names:
        i, j = layout[k]
        same((first | last)[k].flatten(), result["g"][i:j], k)
    check(
        filtered(lines, "EXACT ")[-21:]
        == [f"EXACT {k} {j - i} {j - i} -" for k, (i, j) in layout.items()],
        "gradients",
    )
    fields = []
    for field in FIELDS:
        fields.extend(
            f"PARAM live{n} {field} {k} {i} {j} {j - i} {j - i}"
            for k, (i, j) in layout.items()
        )
        fields.append(f"FIELD live{n} {field} {N} {N} 21 21 -")
    check(filtered(lines, ("PARAM ", "FIELD ")) == fields, "state rows")
    check(filtered(lines, "STATE ") == [f"STATE {n} " + state_hash(result)], "state")
    baseline = filtered((HERE / "series16.log").read_text().splitlines(), "MATCH ")
    check(filtered(lines, "MATCH ") == baseline[max(0, n - 2) : n], "baseline")
    stamp = digest(*(result[k] for k in ("loss", "g", *FIELDS)))
    check(
        f"MATCH {n} {result['loss'].view(torch.int32).item():08x} {N} {stamp}"
        == baseline[n - 1],
        "numerics",
    )
    if n == 3:
        check(sha(path / "result.safetensors") == ARCHIVE[3][1], "earlier step 3")
    print(
        "LINKED",
        n,
        "loss",
        result["loss"].item(),
        "forward",
        sum(WIDTH.values()) * 512,
        "grad",
        N,
        "state",
        N * 3,
        "sha",
        sha(path / "result.safetensors"),
    )


def grouped(logs):
    lines, _ = record(logs, "vjp")
    baseline = filtered((HERE / "series16.log").read_text().splitlines(), "MATCH ")
    check(filtered(lines, "MATCH ") == baseline[:100], "trajectory")
    counts = {"y": 163840, "dx": 163840, "dw": 2560, "dup": 163840, "dgate": 163840}
    check(
        filtered(lines, "VJP ")
        == [
            f"VJP {start} {key} {n} {n} -"
            for start in range(1, 101, 10)
            for key, n in counts.items()
        ],
        "groups",
    )
    check("DONE VJP 100" in lines and not filtered(lines, "FAILURE "), "completion")
    print("VJP", sum(counts.values()) * 10, "words over 100 inputs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    grouped(args.logs)
    for n in (3, 4):
        step(args.logs, args.logs.parent / "series20", n)
