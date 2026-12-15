"""Replay the signed-zero and interpolation challenges on sealed captures."""

import argparse
import json
import struct
from collections import Counter
from pathlib import Path

from snapshot67 import SIZE, WIDTH, require, sha

import boundary105 as b
import oracle105
import regression105
from audit103 import check_restart, unpack
from batch103 import KEYS, SPLIT, STEPS

HERE = Path(__file__).resolve().parent
FREEZE = "47e0fee9525edbc5da60925ef67387a6ea294281"
SEED = 318208302371261211398322984564025311490
INF = 0x7F800000
NAN = 0x7FFFFFFF


def verify_files(path, role, pins):
    files = {str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()}
    require(files == set(pins), "inventory")
    for name, pin in pins.items():
        require(sha((path / name).read_bytes()) == pin, name)
    for name in ("FREEZE105.md", "boundary105.py"):
        require(pins[name] == sha((HERE / name).read_bytes()), name)
    if role in ("g3", "history"):
        require(
            pins["regression105.py"] == sha((HERE / "regression105.py").read_bytes()),
            "regression",
        )
    from transcript106 import launch_events, trace105

    launch_events((path / "launch.log").read_text(), role)
    log = (path / "launch.log").read_text().splitlines()
    require(
        log[0].split()[:3] == ["JOB", path.name, role] and log[-1] == "EXIT 0",
        "completion",
    )
    require(log[2:4] == [FREEZE, str(SEED)], "draw")
    require(
        (path / "freeze").read_text().strip() == FREEZE
        and int((path / "seed").read_text()) == SEED,
        "input",
    )
    for line in (path / "code.sha256").read_text().splitlines():
        pin, name = line.split("  ")
        require(sha((HERE.parent / name).read_bytes()) == pin, name)
    require(pins["raw.log"] + "  raw.log" in log, "log pin")
    raw = (path / "raw.log").read_text()
    trace105(raw, role)
    require(
        "Traceback" not in raw
        and "| fatal" not in raw
        and "DONE " + role in raw.splitlines(),
        "runtime",
    )
    if role == "gpu":
        require("GPU 2.14.1+cu130 13.0 NVIDIA GeForce RTX 5090" in raw, "gpu")
        samples = [
            tuple(map(int, line.split(",")))
            for line in (path / "monitor.csv").read_text().splitlines()
        ]
        require(
            samples and all(0 <= u < 45 and 0 <= m < t * 0.45 for u, m, t in samples),
            "samples",
        )
        stats = (len(samples), max(x[0] for x in samples), max(x[1] for x in samples))
        require("MONITOR " + " ".join(map(str, stats)) in log, "monitor")
        print("GPU", *stats)
    else:
        require(
            "TTSimTTDevice chip_id=0" in raw
            and "architecture: blackhole" in raw
            and b.batch.SIM in raw,
            "simulator",
        )
        for file in ("programs_log.yaml", "kernels.yaml"):
            records = (path / "generated/inspector" / file).read_bytes()
            require(
                b"    source: " + b.writer_source().encode() + b"\n" in records,
                "candidate writer",
            )
            if role == "simulate":
                require(
                    b"    source: " + b.special103.source().encode() + b"\n" in records,
                    "old writer",
                )
    print("JOB", role, path.name, pins["raw.log"])
    return raw


def field(raw, n, key, f):
    start = (
        (n - 1) * len(b.LABELS) * 3 + 3 * b.LABELS.index(key) + "wmv".index(f)
    ) * b.SIZE
    return raw[start : start + b.SIZE]


def events(blob):
    for k in b.LABELS:
        for tag, data in zip("wmv", b.vector(SEED, k, 0), strict=True):
            yield f"TRANSFER 0 {k}.{tag} {sha(data)}"
    for n in range(1, 5):
        for k in b.LABELS:
            yield f"TRANSFER {n} {k} {sha(b.vector(SEED, k, n))}"
        for k in b.LABELS:
            data = b"".join(field(blob, n, k, f) for f in "wmv")
            yield f"ROW {n} {k} {n} {sha(data)}"


def difference(a, bits):
    require(len(a) == len(bits) == 4096, "shape")
    delta = signed = 0
    for (x,), (y,) in zip(
        struct.iter_unpack("<I", a), struct.iter_unpack("<I", bits), strict=True
    ):
        if x != y:
            delta += 1
            signed += {x, y} == {0, 0x80000000}
    return delta, signed


def exceptional(k, n, i, f):
    name = k[2:]
    if name == "eps_zero" and (i + 3 * (k[0] == "B")) % 2 and f == "w":
        return NAN
    if name not in ("nonfinite", "nonfinite_base") or n < 2 or not i % 4:
        return None
    kind = i % 3
    if kind == 1:
        return NAN
    if kind == 2:
        return INF if f == "v" else None
    if f == "v":
        return INF
    if name == "nonfinite_base" and n == 2 and f == "m":
        return INF
    return NAN


def verify_exceptions(blob):
    counter = Counter()
    for k in b.LABELS:
        inject = struct.unpack("<1024I", b.vector(SEED, k, 2))
        for n in range(1, 5):
            for f in "wmv":
                data = struct.unpack("<1024I", field(blob, n, k, f))
                for i, u in enumerate(data):
                    want = exceptional(k, n, i, f)
                    if want is None:
                        require((u & 0x7FFFFFFF) < INF, "unexpected nonfinite")
                    else:
                        if (
                            k[2:] == "nonfinite_base"
                            and n == 2
                            and f == "m"
                            and want == INF
                        ):
                            want = inject[i]
                        require(u == want, (k, n, i, f, hex(u), hex(want)))
                        counter[hex(want)] += 1
    return counter


def probe(raw):
    for group in "AB":
        k = group + "_beta0"
        require(
            struct.unpack_from("<I", field(raw, 2, k, "m"))[0] == 0x30800000, "beta0"
        )
        require(
            struct.unpack_from("<4I", field(raw, 1, group + "_v_boundary", "v"))
            == (0, 1, 0, 1),
            "boundary",
        )
    for name in ("sign0", "sign_half", "sign_base"):
        counts = []
        for f in "wmv":
            x = struct.unpack("<1024I", field(raw, 1, "A_" + name, f))
            counts.append(sum(x[i] != x[i + 4] for i in range(1024) if not i & 4))
        require(
            counts == ([0, 0, 0] if name == "sign_base" else [128, 256, 0]),
            "paired zeros",
        )
        print("PAIRS A", name, *counts)


def edge(gpu, tt, logs):
    ref = (gpu / "gpu/states.bin").read_bytes()
    old, new = [
        (tt / f"simulate/{name}.bin").read_bytes() for name in ("old", "candidate")
    ]
    require(len(ref) == len(old) == len(new) == 1572864, "length")
    require(ref == new, "candidate mismatch")
    keep = ("WRITER ", "TRANSFER ", "ROW ")
    require(
        [s for s in logs["gpu"].splitlines() if s.startswith(keep)]
        == list(events(ref)),
        "CUDA events",
    )
    wanted = [
        "WRITER old " + b.WRITER,
        *events(old),
        "WRITER candidate " + regression105.CANDIDATE,
        *events(new),
    ]
    require(
        [s for s in logs["simulate"].splitlines() if s.startswith(keep)] == wanted,
        "TT events",
    )
    print("EXCEPTIONS", dict(verify_exceptions(new)))
    probe(ref)
    rows = [
        "sample\tcase\tstep\tfield\twords\told_diff\tsign_only\tcandidate_diff\told_sha256\tcuda_candidate_sha256"
    ]
    bad = Counter()
    signed = Counter()
    cases = Counter()
    for k in b.LABELS:
        previous = b.vector(SEED, k, 0)
        original = previous
        for n in range(1, 5):
            grad = b.vector(SEED, k, n)
            previous = oracle105.advance(previous, grad, k[2:], n, True)
            original = oracle105.advance(original, grad, k[2:], n, False)
            for f, x, y in zip("wmv", previous, original, strict=True):
                cu = field(ref, n, k, f)
                base = field(old, n, k, f)
                require(x == cu and y == base, "independent arithmetic")
                delta, sign = difference(cu, base)
                bad[f] += delta
                signed[f] += sign
                cases[k] += delta
                rows.append(
                    f"{k[0]}\t{k[2:]}\t{n}\t{f}\t1024\t{delta}\t{sign}\t0\t{sha(base)}\t{sha(cu)}"
                )
    print(
        "OLD_DIFF w m v",
        *(bad[k] for k in "wmv"),
        "signed",
        *(signed[k] for k in "wmv"),
    )
    require(
        bad == {"w": 2091, "m": 14603, "v": 0}
        and signed == {"w": 2048, "m": 1920, "v": 0},
        "control",
    )
    for label in "AB":
        counts = [v for k, v in cases.items() if k[0] == label]
        print(
            "SAMPLE",
            label,
            "old_diff",
            sum(counts),
            "old_exact_cases",
            counts.count(0),
            "candidate",
            16,
        )
    print("MATCH", len(new) // 4, sha(ref))
    return "\n".join(rows) + "\n"


def g3(folder, log, previous):
    raw = (folder / "inputs.bin").read_bytes()
    require(sha(raw) == regression105.INPUTS, "inputs")
    state = (folder / "states.bin").read_bytes()
    require(len(state) == 24 * SIZE, "G3 length")
    standard = (previous / "proof104-gpu-121303/standard.bin").read_bytes()
    require(
        sha(standard)
        == "d58d5f13a7b4a61bcc813e3775513c710f707ffe8d665723830511099a6a0595",
        "104 reference",
    )
    expected = ["READBACK " + sha(raw[:SIZE])] + ["READBACK " + sha(bytes(SIZE))] * 2
    for n in range(1, 9):
        grad = raw[n * SIZE : (n + 1) * SIZE]
        require(
            grad == standard[n * WIDTH - 4 * SIZE : n * WIDTH - 3 * SIZE], "gradient"
        )
        chunk = state[(n - 1) * 3 * SIZE : n * 3 * SIZE]
        require(chunk == standard[n * WIDTH - 3 * SIZE : n * WIDTH], "G3 state")
        expected.extend(["READBACK " + sha(grad), f"STEP {n} {sha(chunk)}"])
    require(
        [s for s in log.splitlines() if s.startswith(("READBACK ", "STEP "))]
        == expected,
        "readback",
    )
    print("G3", len(state) // 4, sha(state))


def history(folder, raw, previous):
    path = folder / "history"
    ref = previous / "batch103-cuda-111538/cuda"
    edge = (path / "edge.bin").read_bytes()
    chain = (path / "chain.bin").read_bytes()
    require(
        sha(edge + chain)
        == "e2f881b2d46b7aa5cd10a1b5862ba1f40516ed526d714d2418ab07684d71c5e2",
        "103 pinned",
    )
    for k, data in (("edge", edge), ("chain", chain)):
        require(data == (ref / (k + ".bin")).read_bytes(), k)
    state = unpack(edge, KEYS, 1, 4)
    seq = unpack(chain, ("long",), 1, STEPS)
    replay = unpack((path / "resume.bin").read_bytes(), ("long",), SPLIT + 1, STEPS)
    saved = (path / "step50.bin").read_bytes()
    check_restart(saved, seq, replay)
    events = []
    for (n, k), data in state.items():
        actual = (0, 1, 1, 2)[n - 1] if k == "none" else n
        events.append(f"ROW {n} {k} {actual} {sha(data)}")
    for (n, k), data in seq.items():
        events.append(f"ROW {n} {k} {n} {sha(data)}")
        if n == SPLIT:
            events.append("SAVE " + sha(saved))
    events.append("RELOAD " + sha(saved))
    events.extend(f"ROW {n} {k} {n} {sha(v)}" for (n, k), v in replay.items())
    require(
        [s for s in raw.splitlines() if s.startswith(("ROW ", "SAVE ", "RELOAD "))]
        == events,
        "resume events",
    )
    print(
        "HISTORY",
        len(edge) // 4,
        len(chain) // 4,
        "RELOAD",
        len(replay) * 3072,
        sha(edge + chain),
    )


def run(root):
    pins = json.loads((HERE / "proof105.json").read_text())
    require(
        len(pins) == 4 and sha(b.writer_source().encode()) == regression105.CANDIDATE,
        "scope",
    )
    jobs = {}
    logs = {}
    for name, role in zip(
        sorted(pins), ("g3", "gpu", "history", "simulate"), strict=True
    ):
        require(name.startswith(f"boundary105-{role}-"), "role")
        jobs[role] = root / "series105" / name
        logs[role] = verify_files(jobs[role], role, pins[name])
    table = edge(jobs["gpu"], jobs["simulate"], logs)
    g3(jobs["g3"], logs["g3"], root / "series104")
    history(jobs["history"], logs["history"], root / "series103")
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = run(args.root).encode()
    path = HERE / "boundary105.tsv"
    if args.write:
        path.write_bytes(data)
    require(path.read_bytes() == data, "report")
    print("PASS", sha(data))
