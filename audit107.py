"""Offline recertification. Inputs are checksummed before comparing the state arrays."""

import argparse
import json
import re
import struct
from pathlib import Path

import audit99
import stream99
from snapshot67 import SIZE, WIDTH, require, sha

import audit106
import batch103
import boundary105
import integer106 as fp
import limits107
import readback107
import regression105
import resume107
import transcript106

HERE = Path(__file__).resolve().parent
MAIN = "c4e954c0c2b2bd512b49856d9189a47d0b526f269904d6d7f03d80c9286647f8"
FREEZE = "0f4438cc015c64a1650b584ddd949f20ad6f98b8"
EXTRA = "4aa0af01e0c86e14b532fe2366382d0bfc10aad9"
MODEL = {
    "p150-pytorch/fresh100.py",
    "p150-pytorch/train66.py",
    "p150-pytorch/train67.py",
    "p150-oss-compat/g3_capture.py",
    "p150-oss-compat/norm48.py",
    "model/bh_mosaic/models/mosaic_block_tt.py",
}
ROLES = ("1", "2", "gpu", "opt", "resume", "sim")
CANDIDATE = regression105.CANDIDATE
OLD = boundary105.WRITER
MARKS = transcript106.TAGS | {"READ", "MODULES", "FINISHED", "CHECKED"}


def manifest(data):
    out = {}
    for line in data.decode().splitlines():
        h, sep, name = line.partition("  ")
        require(
            sep
            and name
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and name not in out
            and re.fullmatch("[0-9a-f]{64}", h),
            "invalid path or digest",
        )
        out[name] = h
    return out


def provenance(before, after, loaded, local, required):
    require(before == after and sha(before) == MAIN, "source inventory changed")
    inventory = manifest(before)
    actual = manifest(loaded)
    require(required <= actual.keys(), "missing executed module")
    for name, pin in actual.items():
        expected = (
            local.get(name[7:]) if name.startswith("worker/") else inventory.get(name)
        )
        require(expected == pin, "module mismatch " + name)
    return actual


def lines(text):
    result = []
    for row in text.splitlines():
        if not row.strip():
            continue
        tag = row.split()[0]
        if tag in MARKS:
            require(
                row == row.strip() and "\t" not in row and "  " not in row, "spacing"
            )
            result.append(row)
        elif re.match(r"^[A-Z][A-Z_]+(?:\s|$)", row.lstrip()):
            raise ValueError("unknown event")
    require(
        not any(s in text for s in ("Traceback", "AssertionError", "| fatal")),
        "process failure",
    )
    return result


def validate_job(folder, role, pins):
    require(
        set(pins)
        == {str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file()},
        "job inventory",
    )
    for name, h in pins.items():
        require(sha((folder / name).read_bytes()) == h, name)
    log = (folder / "launch.log").read_text()
    transcript106.launch_events(log, role)
    start = log.splitlines()
    require(start[0].split()[1] == folder.name and start[2] == FREEZE, "launch")
    required = ["readback107.py", "RULES107.md"]
    if role not in ("1", "2"):
        require(start[3] == EXTRA, "extra protocol")
        required.extend(["limits107.py", "resume107.py", "EXTRA107.md"])
    for name in required:
        require(pins[name] == sha((HERE / name).read_bytes()), name)
    for name in required + [
        "before.sha256",
        "after.sha256",
        "loaded.sha256",
        "raw.log",
    ]:
        require(start.count(pins[name] + "  " + name) == 1, "launch hash " + name)
    print("JOB", role, folder.name, pins["raw.log"])
    if role != "gpu":
        require(
            "eb803bb1529b5a9dfd9f7cf116ff4f8ad39f9b8b" in start and batch103.SIM in log,
            "simulator settings",
        )
        versions = [(boundary105.writer_source(), 1)]
        if role == "sim":
            versions.append((boundary105.special103.source(), 1))
        audit106.inspector(folder, versions)
    else:
        samples = [
            tuple(map(int, line.split(",")))
            for line in (folder / "monitor.csv").read_text().splitlines()
        ]
        require(
            samples and all(0 <= u < 45 and 0 <= v < 0.45 * t for u, v, t in samples),
            "gpu monitor",
        )
        stats = (
            len(samples),
            max(u for u, _, _ in samples),
            max(v for _, v, _ in samples),
        )
        require("MONITOR " + " ".join(map(str, stats)) in start, "monitor")
        print("GPU", *stats)


def program(folder, role, pins, records):
    model = role == "gpu"
    name = "model.log" if model else "raw.log"
    tag = "model-loaded.sha256" if model else "loaded.sha256"
    raw = (folder / name).read_text()
    expected = {"worker/readback107.py", "p150-adamw/integration106.py"}
    if role == "gpu":
        expected.update(MODEL)
        for f in (name, tag, "standard.bin"):
            require(
                pins[f] + "  " + f in (folder / "launch.log").read_text().splitlines(),
                "model file",
            )
    elif role in ("1", "2"):
        expected.update({"p150-pytorch/device88.py", "p150-pytorch/whole96.py"})
    elif role == "opt":
        expected.add("p150-adamw/trajectory104.py")
    elif role == "resume":
        expected.add("worker/resume107.py")
    else:
        expected.add("worker/limits107.py")
    actual = provenance(
        (folder / "before.sha256").read_bytes(),
        (folder / "after.sha256").read_bytes(),
        (folder / tag).read_bytes(),
        pins,
        expected,
    )
    for key, digest in sorted(actual.items()):
        records.append(f"{role}\t{key}\t{digest}")
    events = lines(raw)
    require(
        events[-2:] == [f"MODULES {len(actual)} {pins[tag]}", "FINISHED " + role],
        "module log",
    )
    if role not in ("cuda", "gpu"):
        require(
            "TTSimTTDevice chip_id=0" in raw and "architecture: blackhole" in raw,
            "device",
        )
    print("LOADED", role, len(actual), pins[tag])
    return raw, events[:-2]


def check_gpu(gpu, seq):
    data = (gpu / "standard.bin").read_bytes()
    require(
        sha(data) == audit106.modelcheck106.REFERENCE and len(data) == 8 * WIDTH,
        "8-step reference",
    )
    require(sha((gpu / "new.safetensors").read_bytes()) == audit106.g3.FIXTURE, "input")
    require(
        seq[0]
        == "OPT {'lr': 0.0005, 'betas': (0.25, 0.99), 'eps': 1e-06, 'weight_decay': 0.01, 'foreach': False, 'fused': False}"
        and seq[1].startswith("SAMPLE "),
        "settings",
    )
    ref = [f"CUDA {audit106.GPU} {audit106.g3.FIXTURE}"]
    ref.extend(
        f"STEP reference fresh {n + 1} {sha(data[n * WIDTH : (n + 1) * WIDTH])}"
        for n in range(8)
    )
    require(seq[2:] == [*ref, "REFERENCE " + sha(data)], "reference order")
    print("CUDA_REPLAY", len(data) // 4, sha(data))
    return data


def read_sequence(raw, n):
    snapshot = b"" if n == 1 else (raw / "warm.bin").read_bytes()
    data = (raw / "new.safetensors").read_bytes()
    labels = readback107.inputs(n, data, snapshot)
    require(len(labels) == 65, "transfer number")
    return [f"READ {key} {len(buf) // 4} {sha(buf)}" for key, buf in labels]


def check_g3(folder, n, raw, seq, cu, prior):
    blob = (folder / "output/0.bin").read_bytes()
    inputs = (folder / "new.safetensors").read_bytes()
    reads = read_sequence(folder, n)
    source = audit106.g3.FIXTURE if n == 1 else readback107.WARM
    config = audit106.coefficients(n)
    require(
        seq[0] == " ".join(map(str, ("ABSOLUTE", n, source, CANDIDATE, *config))),
        "step",
    )
    transcript106.check_map(seq[1], "second")
    steps = list(audit99.step_events(1, stream99.batch(inputs, n), config, blob))
    audit99.events(raw.encode(), [*steps, "DONE record 1"])
    (slots,) = [s for s in seq if s.startswith("SLOTS ")]
    expected = [
        *reads[:2],
        steps[0],
        *reads[2:],
        *steps[1:-3],
        slots,
        *steps[-3:],
        "DONE record 1",
        f"CHECKED {n} 65",
    ]
    require(seq[2:] == expected, "readback or operation order")
    target = cu[(n - 1) * WIDTH : n * WIDTH]
    values = audit99.compare(blob, target)
    require(blob == prior, "earlier TT capture")
    print(
        "G3",
        n,
        WIDTH // 4,
        sha(target),
        "output",
        sha(blob),
        "loss",
        struct.unpack("<f", values["loss"])[0],
    )
    return blob, reads


def check_handoff(first, snapshot):
    require(len(first) == audit99.TOTAL and len(snapshot) == 3 * SIZE, "handoff width")
    require(
        first[-3 * SIZE :] == snapshot and sha(snapshot) == readback107.WARM, "handoff"
    )


def check_resume(folder, seq, previous, standard):
    transcript106.check_map(seq[0], "warm")
    snap = (folder / "step50.bin").read_bytes()
    fields = resume107.restore(snap)
    require(
        snap == struct.pack("<I", 50) + standard[49 * 12288 : 50 * 12288], "state 50"
    )
    out = (folder / "restart.bin").read_bytes()
    require(
        len(out) == 50 * 12288 and out == standard[50 * 12288 :] == previous, "resumed"
    )
    expected = [f"TRANSFER 50 {k} {sha(v)}" for k, v in zip("wmv", fields, strict=True)]
    for i in range(50):
        n = i + 51
        expected.append(f"TRANSFER {n} g {sha(batch103.gradient('long', n))}")
        expected.append(f"ROW {n} long {n} {sha(out[12288 * i : 12288 * (i + 1)])}")
    require(seq[1:] == expected, "restore transcript")
    print("RESTART", len(expected) - 50, len(out) // 4, sha(out))


def check_opt(folder, seq, reference):
    transcript106.check_map(seq[0], "g3")
    standard = (reference / "standard.bin").read_bytes()
    source = (folder / "inputs.bin").read_bytes()
    require(
        sha(source) == regression105.INPUTS
        and source
        == regression105.trajectory104.extract(
            (reference / "new.safetensors").read_bytes(), standard
        ),
        "isolated input",
    )
    blob = (folder / "states.bin").read_bytes()
    require(len(blob) == 8 * 3 * SIZE, "isolated length")
    expected = ["READBACK " + sha(source[:SIZE])] + ["READBACK " + sha(bytes(SIZE))] * 2
    for n in range(1, 9):
        raw = blob[(n - 1) * 3 * SIZE : n * 3 * SIZE]
        require(raw == standard[n * WIDTH - 3 * SIZE : n * WIDTH], "state")
        expected.extend(
            [
                "READBACK " + sha(source[n * SIZE : (n + 1) * SIZE]),
                f"STEP {n} {sha(raw)}",
            ]
        )
    require(seq[1:] == [*expected, "DONE g3"], "isolated transcript")
    print("G3_OPT", len(blob) // 4, sha(blob))


def limit_trial(blob):
    require(len(blob) == 4 * 5 * 3 * 4096, "challenge size")
    expected = []
    for k in limits107.KEYS:
        for field, raw in zip("wmv", limits107.vector(0, k, 0), strict=True):
            expected.append(f"TRANSFER 0 {k}.{field} {sha(raw)}")
    p = 0
    for n in range(1, 5):
        for k in limits107.KEYS:
            expected.append(f"TRANSFER {n} {k} {sha(limits107.vector(0, k, n))}")
        for k in limits107.KEYS:
            expected.append(f"ROW {n} {k} {n} {sha(blob[p : p + 12288])}")
            p += 12288
    return expected


def check_limits(gpu, sim, cu_events, tt_events):
    data = (gpu / "cuda/states.bin").read_bytes()
    old = (sim / "sim/old.bin").read_bytes()
    new = (sim / "sim/candidate.bin").read_bytes()
    require(
        cu_events[0].startswith("IDLE ")
        and cu_events[1] == "GPU " + audit106.GPU
        and cu_events[2:] == limit_trial(data),
        "CUDA controls",
    )
    transcript106.check_map(tt_events[0], "simulate")
    require(
        tt_events[1:]
        == [
            "WRITER old " + OLD,
            *limit_trial(old),
            "WRITER candidate " + CANDIDATE,
            *limit_trial(new),
        ],
        "TT controls",
    )
    position = 0
    original = {k: b"".join(limits107.vector(0, k, 0)) for k in limits107.KEYS}
    changed = original.copy()
    for n in range(1, 5):
        for k in limits107.KEYS:
            lr, b1, b2, eps, wd = limits107.config(k)
            constants = fp.constants(b1, b2, n, lr, eps, wd)
            g = limits107.vector(0, k, n)
            block = slice(position, position + 12288)
            original[k] = fp.advance(original[k], g, constants, False)
            changed[k] = fp.advance(changed[k], g, constants, True)
            require(
                original[k] == old[block] and changed[k] == new[block], "integer check"
            )
            require(new[block] == data[block], f"CUDA counterexample {k} step {n}")
            if n == 1:
                print(
                    "LIMIT",
                    k,
                    *(
                        f"{struct.unpack_from('<I', data, position + i * 4096)[0]:08x}"
                        for i in range(3)
                    ),
                )
            position += 12288
    print("EXTREME", position // 4, sha(data))


def run(root):
    pins = json.loads((HERE / "proof107.json").read_text())
    require(
        sha(boundary105.writer_source().encode()) == CANDIDATE
        and len(pins) == len(ROLES),
        "job count",
    )
    jobs = {}
    seq = {}
    raws = {}
    records = ["role\tmodule\tsha256"]
    for role in ROLES:
        (name,) = [s for s in pins if s.startswith("replay107-" + role + "-")]
        folder = root / "series107" / name
        jobs[role] = folder
        validate_job(folder, role, pins[name])
        for sub in ("gpu", "cuda") if role == "gpu" else (role,):
            raws[sub], seq[sub] = program(folder, sub, pins[name], records)
    base = root / "series106"
    (gpu,) = base.glob("probe106-gpu-*")
    (g3,) = base.glob("probe106-g3-*")
    cu = check_gpu(jobs["gpu"], seq["gpu"])
    require(cu == (gpu / "standard.bin").read_bytes(), "GPU replay")
    check_limits(jobs["gpu"], jobs["sim"], seq["cuda"], seq["sim"])
    original = (g3 / "tt1.bin").read_bytes()[: -3 * SIZE] + (
        g3 / "warm.bin"
    ).read_bytes()
    second = (g3 / "output/0.bin").read_bytes()
    first, reads = check_g3(jobs["1"], 1, raws["1"], seq["1"], cu, original)
    check_handoff(first, (jobs["2"] / "warm.bin").read_bytes())
    _, more = check_g3(jobs["2"], 2, raws["2"], seq["2"], cu, second)
    require(len(reads) == len(more) == 65, "transfers")
    print(
        "HANDOFF",
        3 * SIZE // 4,
        "READBACK",
        sum(int(r.split()[2]) for r in reads + more),
    )
    prior = root / "series105/boundary105-history-195720/history"
    standard = (root / "series103/batch103-cuda-111538/cuda/chain.bin").read_bytes()
    check_resume(
        jobs["resume"], seq["resume"], (prior / "resume.bin").read_bytes(), standard
    )
    check_opt(jobs["opt"], seq["opt"], root / "series104/proof104-gpu-121303")
    table = ["step\tname\twords\tsha256"]
    for i, rows in enumerate((reads, more), 1):
        table.extend(str(i) + "\t" + "\t".join(s.split()[1:]) for s in rows)
    return {"modules107.tsv": records, "transfers107.tsv": table}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for filename, rows in run(args.root).items():
        data = ("\n".join(rows) + "\n").encode()
        if args.write:
            (HERE / filename).write_bytes(data)
        require((HERE / filename).read_bytes() == data, filename)
        print("PASS", filename, len(rows) - 1, sha(data))
