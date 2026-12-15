"""Verify both device histories, exact binary32 results, G3 inputs and warm handoff."""

import argparse
import json
from pathlib import Path

import audit99
import stream99
from snapshot67 import SIZE, WIDTH, require, sha

import boundary105
import challenge106 as test
import exact106 as exact
import integer106
import integration106 as g3
import modelcheck106
import transcript106 as transcript
from regression105 import CANDIDATE

HERE = Path(__file__).resolve().parent
G3_PIN = "bc9ea21bdcda84fc967a35b9f5ea262f4f51915a"
CASES_PIN = "aac92253c25c8f1477c0efee951d0e5f53ae1899"
GPU = "2.14.1+cu130 13.0 NVIDIA GeForce RTX 5090"
CASES_CODE = "1575bb93ab4dc0830de985843fe2c00309e043686508f56a429942fecc699676"
G3_CODE = "508573d18b601a248b6cb7d4d34458946d7fd05d0bda0306f139c0f11ee44ce6"


def coefficients(n):
    # Exclude the additional endpoint coefficient derived inside the writer.
    mix, _, *rest = integer106.constants(0.25, 0.99, n)
    return (mix, *rest)


def inspector(root, expected):
    for name in ("kernels.yaml", "programs_log.yaml"):
        data = (root / "generated/inspector" / name).read_bytes()
        for text, count in expected:
            require(
                data.count(b"    source: " + text.encode() + b"\n") == count,
                "kernel " + name,
            )


def verify_job(folder, role, pins, archive):
    require(
        {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
        == set(pins),
        "inventory",
    )
    for k, digest in pins.items():
        require(sha((folder / k).read_bytes()) == digest, k)
    text = (folder / "launch.log").read_text()
    transcript.launch_events(text, role)
    log = text.splitlines()
    require(
        log[0].split()[1] == folder.name
        and log[2] == G3_PIN
        and (folder / "freeze").read_text().strip() == G3_PIN,
        "launch",
    )
    scripts = ["FREEZE106.md", "integration106.py"]
    if role != "g3":
        scripts += ["challenge106.py", "CASES106.md"]
        require(
            log[3:5] == [str(exact.SEED), CASES_PIN]
            and int((folder / "seed").read_text()) == exact.SEED
            and (folder / "cases").read_text().strip() == CASES_PIN,
            "draw",
        )
    for name in scripts:
        require(pins[name] == sha((HERE / name).read_bytes()), name)
    for k in (*scripts, "code.sha256", "raw.log"):
        require(log.count(pins[k] + "  " + k) == 1, "seal " + k)
    require(
        pins["code.sha256"] == (G3_CODE if role == "g3" else CASES_CODE),
        "source manifest",
    )
    deps = (folder / "code.sha256").read_text().splitlines()
    for line in deps:
        pin, path = line.split("  ")
        obj = HERE.parent / path
        if role == "g3" and path in (
            "p150-adamw/audit105.py",
            "p150-adamw/oracle105.py",
            "p150-adamw/test_boundary105.py",
        ):
            obj = archive / Path(path).name
        require(sha(obj.read_bytes()) == pin, path)
    raw = (folder / "raw.log").read_text()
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
        require("MONITOR " + " ".join(map(str, stats)) in log, "GPU samples")
        print("MONITOR", *stats)
    else:
        require(
            "TTSimTTDevice chip_id=0" in raw
            and "architecture: blackhole" in raw
            and "eb803bb1529b5a9dfd9f7cf116ff4f8ad39f9b8b" in log,
            "runtime",
        )
        expected = [(boundary105.writer_source(), 1)]
        if role == "simulate":
            expected.append((boundary105.special103.source(), 1))
        inspector(folder, expected)
    print("JOB", role, folder.name, len(deps), pins["raw.log"])
    return raw


def trial(blob):
    out = []
    require(len(blob) == 4 * 44 * 3 * 4096, "vector size")
    for k in test.LABELS:
        for tag, data in zip("wmv", test.vector(exact.SEED, k, 0), strict=True):
            out.append(f"TRANSFER 0 {k}.{tag} {sha(data)}")
    pos = 0
    for n in range(1, 5):
        for k in test.LABELS:
            out.append(f"TRANSFER {n} {k} {sha(test.vector(exact.SEED, k, n))}")
        for k in test.LABELS:
            out.append(f"ROW {n} {k} {n} {sha(blob[pos : pos + 12288])}")
            pos += 12288
    require(pos == len(blob), "row count")
    return out


def edge(gpu, sim, logs):
    standard = (gpu / "standard.bin").read_bytes()
    require(
        len(standard) == 8 * WIDTH and sha(standard) == modelcheck106.REFERENCE,
        "CUDA archive",
    )
    cu = transcript.events(logs["gpu"])
    require(cu[0].startswith("IDLE ") and cu[1] == "GPU " + GPU, "device")
    rows = trial((gpu / "gpu/states.bin").read_bytes())
    require(cu[2 : 3 + len(rows)] == [*rows, "DONE gpu"], "GPU data")
    tail = cu[3 + len(rows) :]
    require(
        tail[0]
        == "OPT {'lr': 0.0005, 'betas': (0.25, 0.99), 'eps': 1e-06, 'weight_decay': 0.01, 'foreach': False, 'fused': False}"
        and tail[1].startswith("SAMPLE "),
        "settings",
    )
    expected = [f"CUDA {GPU} {g3.FIXTURE}"]
    for n in range(8):
        expected.append(
            f"STEP reference fresh {n + 1} {sha(standard[n * WIDTH : (n + 1) * WIDTH])}"
        )
    require(
        tail[2:] == [*expected, "REFERENCE " + sha(standard), "COMPLETE gpu"],
        "reference events",
    )
    seq = transcript.events(logs["simulate"])
    transcript.check_map(seq[0], "simulate")
    expected = []
    for label, pin in [("old", boundary105.WRITER), ("candidate", CANDIDATE)]:
        expected.append(f"WRITER {label} {pin}")
        expected.extend(trial((sim / "simulate" / (label + ".bin")).read_bytes()))
    require(seq[1:] == [*expected, "DONE simulate"], "TT data")
    print("TRANSFERS", 924, "ROWS", 528)
    return exact.compare(gpu / "gpu", sim / "simulate")


def warm_events(events, w, g, warm):
    transcript.check_map(events[0], "warm")
    expected = ["TRANSFER " + sha(x) for x in (w, bytes(SIZE), bytes(SIZE), g)]
    expected += [
        "WARM " + sha(warm) + " " + " ".join(map(str, coefficients(1))),
        "COMPLETE warm",
    ]
    require(events[1:] == expected, "warm events")


def model(gpu, tt, raw):
    fixture = (tt / "new.safetensors").read_bytes()
    require(
        sha(fixture) == g3.FIXTURE
        and fixture == (gpu / "new.safetensors").read_bytes(),
        "fixture",
    )
    first = (tt / "tt1.bin").read_bytes()
    w, g = g3.first(fixture, first)
    warm = (tt / "warm.bin").read_bytes()
    reference = (gpu / "standard.bin").read_bytes()
    require(
        len(warm) == 3 * SIZE and warm == reference[WIDTH - 3 * SIZE : WIDTH],
        "warm state",
    )
    inspector(tt / "warm-diagnostics", [(boundary105.writer_source(), 1)])
    warm_events(transcript.events((tt / "warm.log").read_text()), w, g, warm)
    audit99.compare(first[: -3 * SIZE] + warm, reference[:WIDTH])
    second = (tt / "output/0.bin").read_bytes()
    require({p.name for p in (tt / "output").iterdir()} == {"0.bin"}, "step count")
    seq = transcript.events(raw)
    expected = (
        "ABSOLUTE 2 "
        + sha(warm)
        + " "
        + CANDIDATE
        + " "
        + " ".join(map(str, coefficients(2)))
    )
    require(
        seq[0] == expected and seq[-2:] == ["DONE record 1", "COMPLETE second"],
        "batch binding",
    )
    transcript.check_map(seq[1], "second")
    inputs = stream99.batch(fixture, 2)
    rows = list(audit99.step_events(1, inputs, coefficients(2), second))
    audit99.events(raw.encode(), [*rows, "DONE record 1"])
    slots = [s for s in seq if s.startswith("SLOTS ")]
    require(
        len(slots) == 1
        and [s for s in seq[2:-2] if not s.startswith("SLOTS ")] == rows,
        "G3 graph order",
    )
    audit99.compare(second, reference[WIDTH : 2 * WIDTH])
    print("WARM", len(warm) // 4, sha(warm))
    for i in (0, 1):
        print("G3", i + 1, WIDTH // 4, sha(reference[i * WIDTH : (i + 1) * WIDTH]))


def run(root, archive):
    pins = json.loads((HERE / "proof106.json").read_text())
    require(
        len(pins) == 3 and sha(boundary105.writer_source().encode()) == CANDIDATE,
        "scope",
    )
    logs = {}
    jobs = {}
    for name, role in zip(sorted(pins), ("g3", "gpu", "simulate"), strict=True):
        require(name.startswith(f"probe106-{role}-"), "role")
        jobs[role] = root / name
        logs[role] = verify_job(jobs[role], role, pins[name], archive)
    rows = edge(jobs["gpu"], jobs["simulate"], logs)
    model(jobs["gpu"], jobs["g3"], logs["g3"])
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = run(a.root, a.archive).encode()
    path = HERE / "challenge106.tsv"
    if a.write:
        path.write_bytes(data)
    require(path.read_bytes() == data, "table")
    print("PASS", sha(data))
