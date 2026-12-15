"""Fail-closed AdamW holdout audit. No device access. Requires four sealed jobs."""

import argparse
import json
import struct
from functools import partial
from pathlib import Path

import audit99
import stream99
from snapshot67 import SIZE, WIDTH, require, sha

import holdout104 as h
import pages85
from batch103 import KEYS, SIM, words
from independent104 import trajectory

HERE = Path(__file__).resolve().parent
FREEZE = "11d23f935ebf5d67f121d5db5e940209f27ad063"
CHECKED = "c77abd398cd05fa9ded109162445a6380d4507ff"
SEED = 268009059154678679879100559448288005411
FIXTURE = "19b3220b61d3ff2172cabe2f65655300ac44de6bf0059d78bf2fb4d7e7604e38"
STANDARD = "d58d5f13a7b4a61bcc813e3775513c710f707ffe8d665723830511099a6a0595"
CODE = "ff6aa3e10edacaffee6a9d63354bd0be35d6d646421a8ba74c3ee74bc56a2c49"
ORIGINAL = "649d2dea12600c2c92311f50a21664bf6c91adbdcab12de86f4df75f11afb703"
GPU = "CUDA 2.14.1+cu130 13.0 NVIDIA GeForce RTX 5090"


def worker(folder, role, pins):
    files = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
    require(set(pins) == files, "manifest")
    for name, pin in pins.items():
        require(sha((folder / name).read_bytes()) == pin, name)
    require(
        pins["code.sha256"] == CODE
        and pins["REVIEW104.md"] == sha((HERE / "REVIEW104.md").read_bytes()),
        "source inventory",
    )
    code = {}
    for line in (folder / "code.sha256").read_text().splitlines():
        pin, name = line.split("  ")
        code[name] = pin
        require(sha((HERE.parent / name).read_bytes()) == pin, name)
    require(
        (folder / "freeze").read_text().strip() == FREEZE
        and (folder / "seed").read_text().strip() == str(SEED),
        "seed",
    )
    log = (folder / "launch.log").read_text().splitlines()
    require(
        log[0].split()[:3] == ["JOB", folder.name, role]
        and log[2:4] == [FREEZE, str(SEED)]
        and log[-1] == "EXIT 0",
        "launch",
    )
    if role == "g3":
        require(
            pins["holdout104.py"] == ORIGINAL and f"NEW {SEED} 2.5.4 {FIXTURE}" in log,
            "draw",
        )
    else:
        require(
            log[8 if role == "opt" else 7] == CHECKED
            and pins["holdout104.py"] == sha((HERE / "holdout104.py").read_bytes()),
            "instrumentation",
        )
    for k in ("holdout104.py", "REVIEW104.md", "code.sha256", "raw.log"):
        require(f"{pins[k]}  {k}" in log, k)
    raw = (folder / "raw.log").read_text()
    require("Traceback" not in raw and "| fatal" not in raw, "worker")
    if role == "gpu":
        samples = [
            tuple(map(int, x.split(",")))
            for x in (folder / "monitor.csv").read_text().splitlines()
        ]
        require(
            samples and all(0 <= u < 45 and 0 <= v < t * 0.45 for u, v, t in samples),
            "monitor",
        )
        stats = (len(samples), max(x[0] for x in samples), max(x[1] for x in samples))
        require("MONITOR " + " ".join(map(str, stats)) in log, "sample total")
        require(
            [s for s in raw.splitlines() if s.startswith("CUDA ")]
            == [GPU, GPU + " " + FIXTURE],
            "cuda",
        )
        print("MONITOR", *stats)
    else:
        require(
            "TTSimTTDevice chip_id=0" in raw
            and "architecture: blackhole" in raw
            and "eb803bb1529b5a9dfd9f7cf116ff4f8ad39f9b8b" in log,
            "ttsim",
        )
        (mapped,) = [x for x in raw.splitlines() if x.startswith("MAPPED ")]
        require(
            mapped.split()[2:]
            == ([] if role == "opt" else ["libttsim_bh.so"])
            + [SIM]
            + ([h.WRITER] if role in ("stress", "opt") else []),
            "library",
        )
        # Inspector embeds multiline source literally, not as a YAML scalar.
        writer = b"    source: " + h.special103.source().encode() + b"\n"
        count = 2 if role == "stress" else 1
        for name in ("kernels.yaml", "programs_log.yaml"):
            payload = (folder / "generated/inspector" / name).read_bytes()
            require(payload.count(writer) == count, "inspector " + name)
        print("SOURCE", role, count, h.WRITER)
    print("JOB", role, folder.name, pins["raw.log"])
    return raw


def bits(key, n, field, index, gradient):
    """None requires a finite word. Exceptional words have one exact representation."""
    if n < 3 or index % 4 == 0:
        return None
    if key == "nan":
        return 0x7FFFFFFF
    if key == "overflow" and field == "v":
        return 0x7F800000
    if key == "infinity":
        if field == "v":
            return 0x7F800000
        if field == "m" and n == 3:
            return struct.unpack_from("<I", gradient, 4 * index)[0]
        return 0x7FFFFFFF
    return None


def check_values(key, n, field, data, gradient):
    count = 0
    for i, (word,) in enumerate(struct.iter_unpack("<I", data)):
        pattern = bits(key, n, field, i, gradient)
        if pattern is None:
            require(
                (word & 0x7FFFFFFF) < 0x7F800000, f"nonfinite {key}/{n}/{field}/{i}"
            )
        else:
            require(word == pattern, f"exception {key}/{n}/{field}/{i}")
            count += 1
    return count


def check_events(raw, events):
    require(
        [r for r in raw.splitlines() if r.startswith(("CASE ", "TRANSFER ", "ROW "))]
        == events,
        "input/readback/step transcript",
    )


def edge(gpu, tt, logs):
    init = partial(h.weights, SEED)
    grad = partial(h.sample, SEED)

    def pin(data):
        return sha(data) if data is not None else "NONE"

    events = [
        "CASE "
        + k
        + " "
        + sha(init(k))
        + " "
        + " ".join(pin(grad(k, n)) for n in range(1, 5))
        for k in KEYS
    ]
    events.extend(f"TRANSFER 0 {k} {sha(init(k))}" for k in KEYS)
    rows = [
        "case\tstep\tparameter_step\tfield\tbyte_offset\twords\texceptional\tshared_sha256"
    ]
    pos = 0
    exc = 0
    require(len(gpu) == len(tt) == 1376256, "length")
    for n, k, step, independent in trajectory(KEYS, init, grad):
        if k == KEYS[0]:
            events.extend(f"TRANSFER {n} {name} {pin(grad(name, n))}" for name in KEYS)
        require(step == ((1, 1, 2, 2)[n - 1] if k == "none" else n), "step")
        length = 4 * words(k)
        require(len(independent) == 3 * length, "width")
        events.append(f"ROW {n} {k} {step} {sha(independent)}")
        g = grad(k, 3)
        for i, f in enumerate("wmv"):
            part = slice(pos, pos + length)
            a, b = gpu[part], tt[part]
            exceptional = check_values(k, n, f, a, g)
            require(
                a == b == independent[i * length : (i + 1) * length],
                f"{k} step {n} {f}",
            )
            rows.append(
                f"{k}\t{n}\t{step}\t{f}\t{pos}\t{words(k)}\t{exceptional}\t{sha(a)}"
            )
            pos += length
            exc += exceptional
    require(pos == len(gpu) and exc == 10752 and len(rows) == 157, "coverage")
    require(len(logs) == 2, "both transcripts")
    for raw in logs:
        check_events(raw, events)
    print(
        "EDGE",
        len(rows) - 1,
        pos // 4,
        "finite",
        pos // 4 - exc,
        "nonfinite",
        exc,
        sha(tt),
    )
    print("PER_DEVICE", 63, "readbacks", 2, "absent")
    return "\n".join(rows) + "\n"


def model(gpu, tt, log_cuda, log_tt):
    new = (gpu / "new.safetensors").read_bytes()
    require(
        sha(new) == FIXTURE and new == (tt / "new.safetensors").read_bytes(), "G3 input"
    )
    ref = (gpu / "standard.bin").read_bytes()
    require(sha(ref) == STANDARD and len(ref) == 8 * WIDTH, "G3 reference")
    expected = [
        f"STEP reference fresh {n + 1} {sha(ref[n * WIDTH : (n + 1) * WIDTH])}"
        for n in range(8)
    ]
    require(
        [x for x in log_cuda.splitlines() if x.startswith("STEP ")] == expected
        and log_cuda.splitlines()[-1] == "REFERENCE " + STANDARD,
        "CUDA steps",
    )
    require(
        [x for x in log_tt.splitlines() if x.startswith("G3 ")]
        == [
            f"G3 {FIXTURE} {h.WRITER} "
            + sha((HERE.parent / "p150-pytorch/fresh100.py").read_bytes())
        ],
        "G3 writer",
    )
    require({f.name for f in (tt / "output").iterdir()} == {"0.bin"}, "output")
    blob = (tt / "output/0.bin").read_bytes()
    batch = stream99.batch(new, 1)
    _, configs = pages85.capture((HERE / "slots85.log").read_text().splitlines())
    audit99.events(
        log_tt.encode(),
        [*audit99.step_events(1, batch, configs[1], blob), "DONE record 1"],
    )
    vals = audit99.compare(blob, ref[:WIDTH])
    print(
        "G3",
        WIDTH // 4,
        "loss",
        struct.unpack("<f", vals["loss"])[0],
        sha(ref[:WIDTH]),
        sha(blob),
    )
    print("GRAD", 21, SIZE // 4, "STATE", 3 * SIZE // 4)


def diagnostic(gpu, tt, raw):
    from trajectory104 import extract

    ref = (gpu / "standard.bin").read_bytes()
    data = extract((gpu / "new.safetensors").read_bytes(), ref)
    require(data == (tt / "inputs.bin").read_bytes(), "isolated inputs")
    require(
        (tt / "trajectory104.py").read_bytes()
        == (HERE / "trajectory104.py").read_bytes(),
        "isolated runner",
    )
    rows = (tt / "states.bin").read_bytes()
    require(len(rows) == 24 * SIZE, "isolated length")
    events = ["READBACK " + sha(data[:SIZE])] + ["READBACK " + sha(bytes(SIZE))] * 2
    for n in range(1, 9):
        g = data[n * SIZE : (n + 1) * SIZE]
        state = rows[(n - 1) * 3 * SIZE : n * 3 * SIZE]
        require(state == ref[n * WIDTH - 3 * SIZE : n * WIDTH], f"isolated {n}")
        events.extend(["READBACK " + sha(g), f"STEP {n} {sha(state)}"])
        print("ISOLATED", n, 3 * SIZE // 4, sha(g), sha(state))
    require(
        [s for s in raw.splitlines() if s.startswith(("READBACK ", "STEP "))] == events,
        "isolated steps",
    )
    print("DIAGNOSTIC", 24 * SIZE // 4, sha(rows))


def run(root):
    pins = json.loads((HERE / "proof104.json").read_text())
    require(len(pins) == 4 and sha(h.special103.source().encode()) == h.WRITER, "scope")
    jobs = {}
    logs = {}
    for name, role in zip(sorted(pins), ("g3", "gpu", "opt", "stress"), strict=True):
        jobs[role] = root / name
        logs[role] = worker(root / name, role, pins[name])
    gpu = jobs["gpu"]
    table = edge(
        (gpu / "cuda/edge.bin").read_bytes(),
        (jobs["stress"] / "simulate/edge.bin").read_bytes(),
        [logs["gpu"], logs["stress"]],
    )
    model(gpu, jobs["g3"], logs["gpu"], logs["g3"])
    diagnostic(gpu, jobs["opt"], logs["opt"])
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = run(args.root).encode()
    path = HERE / "proof104.tsv"
    if args.write:
        path.write_bytes(data)
    require(path.read_bytes() == data, "table")
    print("PASS", sha(data))
