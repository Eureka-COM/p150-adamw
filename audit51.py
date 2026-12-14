"""Read-only comparison of two CUDA runs with the frozen G3 reference. No torch."""

import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = "7151b68e0cc5bc1fb2f76ada03a7a6668895e2611b7df6aa2cdf5b93f79653b7"
TRAJECTORY = "da0cb07ea73097460be4219f75e07610bf4783fd5c151291bf4fb658ba754765"
SHAPES = {
    "out": [1, 64, 128],
    "loss": [],
    "dx": [1, 64, 128],
    **{k: [199976] for k in "gwmv"},
}
ROW = 4 * sum(math.prod(shape) for shape in SHAPES.values())
JOBS = {
    "train": (
        "g351-train-235054",
        "8830faf38500fc57f6ed6abbbb525462a123e13be44920fb4714a8931aa4a826",
        "44994ea51b403d1fdea4577fd2fae9e0be317c27f9f138fba2d2cd2e2b1704a2",
        "1d4273b5729fabc2db3a63be876225a4d87e3752b5b3ff5e6962cfd809285016",
    ),
    "sqrt": (
        "g351-sqrt-235314",
        "2cb37ab60da62d491f8f36c3024692261d44f389b5a8bcfe2602a56763d8a2e3",
        "c3d92d1d1eb85414789435999e38536b37b147964e50b8fe453b1189bb49df9d",
        "ea66b737b3e7a575452865b15effaa97eb7b6fbb07e6ef59b876f42056788878",
    ),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def checked(p, pin):
    b = p.read_bytes()
    require(digest(b) == pin, str(p))
    return b


def provenance(root, label):
    job, src, mon, log = JOBS[label]
    path = root / job
    lines = checked(HERE / (label + "51.log"), log).decode().splitlines()
    require(lines[-1] == "EXIT 0", "exit")
    for line in checked(path / "source.sha256", src).decode().splitlines():
        pin, name = line.split()
        checked(path / name, pin)
        if name in {"order46.py", "gpu_train51.py", "gpu_sqrt51.py", "sqrt51.cpp"}:
            checked(HERE / name, pin)
    samples = [
        tuple(map(int, r.split(",")))
        for r in checked(path / "monitor.csv", mon).decode().splitlines()
    ]
    require(
        all(0 <= gpu < 45 and 0 <= used < 0.45 * total for gpu, used, total in samples),
        "load",
    )
    peak = (len(samples), max(r[0] for r in samples), max(r[1] for r in samples))
    require(f"MONITOR {peak[0]} {peak[1]} {peak[2]}" in lines, "monitor summary")
    print("VERIFIED", job, *peak)
    return lines


def ranges(lines):
    expected = [
        f"RANGE {e << 23:#x} {(e + 1) << 23:#x} {(e + 1) << 23}" for e in range(255)
    ]
    require(
        [l for l in lines if l.lstrip().startswith("RANGE")] == expected, "range gaps"
    )


def segment(raw, reference, state_line, n):
    require(len(raw) == ROW, "truncated row")
    start = 8 + int.from_bytes(reference[:8], "little")
    header = json.loads(reference[8:start])
    require(set(header) == set(SHAPES) | ({"h"} if n == 1 else set()), "fields")
    position = 0
    hashes = ["STATE", str(n)]
    for k, shape in SHAPES.items():
        info = header[k]
        i, j = info["data_offsets"]
        size = 4 * math.prod(shape)
        require(
            info["dtype"] == "F32"
            and info["shape"] == shape
            and 0 <= i < j <= len(reference) - start
            and j - i == size,
            k,
        )
        part = raw[position : position + size]
        require(part == reference[start + i : start + j], f"step {n} field {k}")
        if k in ("g", "w", "m", "v"):
            hashes.append(digest(part))
        position += size
    require(" ".join(hashes) == state_line, f"replay {n}")


def audit(root):
    train = provenance(root, "train")
    replay = provenance(root, "sqrt")
    ranges(replay)
    require(
        [s for s in replay if s.startswith("ROOT ")]
        == ["ROOT 71 174205 347fffff 3a000000 39ffffff 3a337a8d 3a337a8c"],
        "root",
    )
    arith = [f"ARITH {n} 0 0 {int(n == 71)} 0 0" for n in range(1, 101)]
    require(
        [s for s in train if s.startswith("ARITH ")] == arith, "arithmetic diagnostics"
    )
    steps = [s for s in train if s.startswith("STEP ")]
    states = [s for s in replay if s.startswith("STATE ")]
    require(len(steps) == len(states) == 100, "event count")
    base = root / "g345-5090-222419"
    rows = checked(base / "SHA256SUMS", MANIFEST).decode().splitlines()
    pins = {file: pin for pin, file in map(str.split, rows)}

    def get(file):
        return checked(base / file, pins[file])

    layout = json.loads(get("layout.json"))
    require(len(layout) == len(dict(layout)) == 21, "layout")
    offset = 0
    for name, shape in layout:
        end = offset + math.prod(shape)
        if offset <= 174205 < end:
            print("INDEX", name, 174205 - offset)
        offset = end
    require(offset == 199976, "parameters")
    whole = hashlib.sha256()
    with (root / JOBS["train"][0] / "trajectory.bin").open("rb") as stream:
        for n in range(1, 101):
            raw = stream.read(ROW)
            require(
                steps[n - 1]
                == f"STEP {n} f.attention f.ffn b.ffn b.attention {digest(raw)}",
                "step",
            )
            segment(raw, get(f"step{n}.safetensors"), states[n - 1], n)
            if n == 71:
                i = len(raw) - 4 * (199976 - 174205)
                require(
                    int.from_bytes(raw[i : i + 4], "little") == 0x347FFFFF, "v at 71"
                )
            whole.update(raw)
        require(
            not stream.read(1)
            and whole.hexdigest() == TRAJECTORY
            and "DONE " + TRAJECTORY in train,
            "trajectory",
        )
    print("MATCH G3", len(steps) * len(SHAPES), ROW * 100 // 4, "FP32 words bytewise")
    print("MATCH REPLAY 100 gradient and 300 state digests, 59992800 state words")
    print(
        "VERIFIED 255 ranges, 2139095040 nonnegative finite patterns, plus negative zero"
    )
    print("PASS CUDA only")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
