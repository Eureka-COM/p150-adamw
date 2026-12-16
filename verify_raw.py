"""Check the bit-exact claims directly on the raw result arrays (rounds 105-108).

Needs only Python 3.10+ (standard library). Download and unpack an archive from
the GitHub releases, then run:

    # Rounds 105-107 (evidence-v1, single path, 37 files)
    python3 -B verify_raw.py path/to/p150-adamw-evidence-arrays

    # Round 108 (evidence-v2, single & foreach + unseen seed, 13 files)
    python3 -B verify_raw.py path/to/p150-adamw-evidence-round108

Step 1 checks the SHA-256 of every array file against the manifests in evidence/.
Step 2 compares Tenstorrent simulator outputs with PyTorch CUDA outputs word by
word (FP32 bit patterns, including the sign of zero and NaN payloads).
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
STATE = 4 * 199976  # one FP32 copy of all G3 weights, in bytes
STEP = 4 * 816289  # all FP32 words recorded for one G3 update, in bytes
ROW = 3 * 4 * 1024  # w, m, v for 1,024 elements, in bytes


def sha(data):
    return hashlib.sha256(data).hexdigest()


def words(n_bytes):
    return n_bytes // 4


class Report:
    def __init__(self):
        self.failed = 0

    def check(self, label, ok, n_words):
        print(f"{'OK  ' if ok else 'FAIL'} {label}: {n_words:,} words")
        self.failed += not ok


def verify_rounds_105_107(root, report):
    print("Step 1 (rounds 105-107): file hashes")
    files = {}
    sources = [(s, f"proof{s}.json", None) for s in ("105", "106", "107")]
    # CUDA references reused by round 107, recorded in earlier rounds.
    sources += [
        ("103", "batch103.json", ("batch103-cuda-111538", "cuda/chain.bin")),
        ("104", "proof104.json", ("proof104-gpu-121303", "standard.bin")),
    ]
    for series, manifest, only in sources:
        proof = json.loads((EVIDENCE / manifest).read_text(encoding="utf-8"))
        for run, entries in proof.items():
            for name, digest in entries.items():
                if not name.endswith((".bin", ".safetensors")):
                    continue
                if only and (run, name) != only:
                    continue
                path = root / f"series{series}" / run / name
                data = path.read_bytes() if path.exists() else b""
                ok = sha(data) == digest
                if not ok:
                    print("FAIL hash", path.relative_to(root))
                report.failed += not ok
                files[f"{run}/{name}"] = data
    print(f"{len(files)} files checked")
    if report.failed:
        return

    def f(key):
        return files[key]

    print("\nStep 2 (rounds 105-107): simulator vs PyTorch CUDA")
    # 32 predeclared boundary cases (round 105).
    cuda = f("boundary105-gpu-195414/gpu/states.bin")
    tt = f("boundary105-simulate-195345/simulate/candidate.bin")
    report.check("105 boundary cases, candidate kernel", cuda == tt, words(len(cuda)))
    old = f("boundary105-simulate-195345/simulate/old.bin")
    report.check("105 boundary cases, old kernel differs (negative control)", cuda != old, words(len(old)))

    # 44 unseen challenge cases (round 106).
    cuda = f("probe106-gpu-201029/gpu/states.bin")
    tt = f("probe106-simulate-200958/simulate/candidate.bin")
    report.check("106 challenge cases", cuda == tt, words(len(cuda)))

    # Two G3 model updates (round 107): every gradient and state slice.
    standard = f("replay107-gpu-205859/standard.bin")
    runs = {"1": f("replay107-1-210013/output/0.bin"), "2": f("replay107-2-210238/output/0.bin")}
    total = 0
    ok = True
    with open(EVIDENCE / "ranges107.tsv", newline="", encoding="utf-8") as table:
        for row in csv.DictReader(table, delimiter="\t"):
            n = int(row["words"]) * 4
            a = runs[row["step"]][int(row["byte_offset"]) :][:n]
            b = standard[int(row["cuda_byte"]) :][:n]
            ok &= len(a) == n and a == b and sha(a) == row["sha256"]
            total += n
    report.check("107 G3 two updates, 174 slices", ok, words(total))

    # Eight updates of the same layer with recorded real gradients (round 107).
    states = f("replay107-opt-205408/states.bin")
    reference = f("proof104-gpu-121303/standard.bin")
    ok = len(states) == 8 * 3 * STATE and all(
        states[(n - 1) * 3 * STATE : n * 3 * STATE]
        == reference[n * STEP - 3 * STATE : n * STEP]
        for n in range(1, 9)
    )
    report.check("107 G3 eight updates from real gradients", ok, words(len(states)))

    # Resume in a separate process after 50 of 100 updates.
    chain = f("batch103-cuda-111538/cuda/chain.bin")  # 100 CUDA updates in one process
    restart = f("replay107-resume-205058/restart.bin")
    step50 = f("replay107-resume-205058/step50.bin")
    ok = (
        len(chain) == 100 * ROW
        and step50[4:] == chain[49 * ROW : 50 * ROW]
        and restart == chain[50 * ROW :]
    )
    report.check("107 resumed updates 51-100", ok, words(len(restart)))

    # Extreme finite and non-finite inputs.
    cuda = f("replay107-gpu-205859/cuda/states.bin")
    tt = f("replay107-sim-205958/sim/candidate.bin")
    report.check("107 extreme values", cuda == tt, words(len(cuda)))


def verify_round_108(r108_dir, report):
    print("Step 1 (round 108): file hashes")
    manifest = json.loads((EVIDENCE / "proof108.json").read_text(encoding="utf-8"))
    files = {}
    before_fail = report.failed
    for name, digest in manifest["raw_arrays"].items():
        path = r108_dir / name
        data = path.read_bytes() if path.exists() else b""
        ok = sha(data) == digest
        if not ok:
            print("FAIL hash", path.name)
        report.failed += not ok
        files[name] = data
    print(f"{len(files)} files checked")
    if report.failed != before_fail:
        return

    print("\nStep 2 (round 108): simulator vs PyTorch CUDA")
    pairs = [
        ("108 nasty108 single", "nasty-gpu-single.bin", "nasty-sim-single.bin", True),
        ("108 nasty108 foreach", "nasty-gpu-foreach.bin", "nasty-sim-foreach.bin", True),
        ("108 nasty108 single vs foreach differs (negative control)", "nasty-gpu-single.bin", "nasty-gpu-foreach.bin", False),
        ("108 nasty108 single vs fused differs (negative control)", "nasty-gpu-single.bin", "nasty-gpu-fused.bin", False),
        ("108 challenge108 single", "c106-gpu-single.bin", "c106-sim-single.bin", True),
        ("108 challenge108 foreach", "c106-gpu-foreach.bin", "c106-sim-foreach.bin", True),
        ("108 challenge108 single vs foreach differs (negative control)", "c106-gpu-single.bin", "c106-gpu-foreach.bin", False),
        ("108 unseen108 single", "unseen-gpu-single.bin", "unseen-sim-single.bin", True),
        ("108 unseen108 foreach", "unseen-gpu-foreach.bin", "unseen-sim-foreach.bin", True),
        ("108 unseen108 single vs foreach differs (negative control)", "unseen-gpu-single.bin", "unseen-gpu-foreach.bin", False),
        ("108 G3 8 updates (64 cores, 226 pages) single", "g3-8steps-gpu-single.bin", "g3-8steps-sim-single.bin", True),
        ("108 G3 8 updates (64 cores, 226 pages) foreach", "g3-8steps-gpu-foreach.bin", "g3-8steps-sim-foreach.bin", True),
        ("108 G3 8 updates single vs foreach differs (negative control)", "g3-8steps-gpu-single.bin", "g3-8steps-gpu-foreach.bin", False),
    ]
    for label, a_name, b_name, expect_equal in pairs:
        a, b = files[a_name], files[b_name]
        ok = (a == b) if expect_equal else (len(a) == len(b) and a != b)
        report.check(label, ok, words(len(a)))

    # Separate-process resume (step 50 -> 51..100) for both single and foreach.
    for mode in ("single", "foreach"):
        chain = files[f"resume-100-gpu-{mode}.bin"]
        step50 = files[f"resume-step50-sim-{mode}.bin"]
        restart = files[f"resume-51to100-sim-{mode}.bin"]
        ok = (
            len(chain) == 100 * ROW
            and step50[4:] == chain[49 * ROW : 50 * ROW]
            and restart == chain[50 * ROW :]
        )
        report.check(f"108 resumed updates 51-100 ({mode})", ok, words(len(restart)))
    report.check(
        "108 resumed 100 updates single vs foreach differs (negative control)",
        files["resume-100-gpu-single.bin"] != files["resume-100-gpu-foreach.bin"],
        words(len(files["resume-100-gpu-single.bin"])),
    )


def main(root):
    root = Path(root)
    report = Report()
    ran = False

    if (root / "series105").is_dir():
        verify_rounds_105_107(root, report)
        ran = True

    r108_dir = None
    if (root / "nasty-gpu-single.bin").is_file():
        r108_dir = root
    elif (root / "series108").is_dir():
        r108_dir = root / "series108"

    if r108_dir is not None:
        if ran:
            print()
        verify_round_108(r108_dir, report)
        ran = True

    if not ran:
        print(f"FAIL: no recognized evidence directory found under {root}")
        return 1

    print("\nPASS" if report.failed == 0 else f"\nFAIL ({report.failed})")
    return 0 if report.failed == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
