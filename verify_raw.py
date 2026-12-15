"""Check the bit-exact claims directly on the raw result arrays of rounds 105-107.

Needs only Python 3.10+ (standard library). Download and unpack the arrays from
the GitHub release, then run:

    python3 -B verify_raw.py path/to/p150-adamw-evidence-arrays

Step 1 checks the SHA-256 of all 37 array files against the manifests in evidence/
(proof105-107.json, plus the two CUDA references reused from rounds 103 and 104).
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


def main(root):
    root = Path(root)
    report = Report()

    print("Step 1: file hashes")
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
        return 1

    def f(key):
        return files[key]

    print("\nStep 2: simulator vs PyTorch CUDA")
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

    print("\nPASS" if report.failed == 0 else f"\nFAIL ({report.failed})")
    return 0 if report.failed == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
