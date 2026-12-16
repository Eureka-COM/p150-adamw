"""Standalone check: regenerate Round 106 and Round 108 cases and replay the bit-exact reference.

Needs only Python 3.10+ (standard library). No GPU, PyTorch, or Tenstorrent software.

It verifies:
1. Round 106 challenge cases (44 cases x 4 updates, 528 slices, 540,672 words)
   against evidence/challenge106.tsv (single path new & old negative control).
2. Round 108 challenge cases (44 cases x 4 updates, 528 slices, 540,672 words)
   against evidence/challenge108.tsv (single and foreach paths).
3. Round 108 nasty cases (36 cases x 12 updates, 1,296 slices, 1,327,104 words)
   against evidence/nasty108.tsv (single, foreach, and integer-step negative control
   for cross_2p24).
"""

import ast
import csv
import hashlib
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
sys.path.insert(0, str(EVIDENCE))

import integer106 as fp  # noqa: E402
import nasty108  # noqa: E402

SEED = 211853908564901833022619119318472744556  # exact106.SEED
SIZE = 1024


def load_challenge():
    # Execute only the constants and vector() from challenge106.py, so the
    # generator is the exact code used in the recorded run.
    tree = ast.parse((EVIDENCE / "challenge106.py").read_text(encoding="utf-8"))
    keep = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in ("vector", "settings"))
        or (
            isinstance(node, ast.Assign)
            and {getattr(t, "id", None) for t in node.targets}
            & {"BETAS", "FAMILIES", "LABELS", "SIGN"}
        )
    ]
    space = {"hashlib": hashlib, "struct": struct}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "challenge106.py", "exec"), space)
    return space


def verify_challenge106(table=EVIDENCE / "challenge106.tsv"):
    c = load_challenge()
    expected = {}
    with open(table, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            expected[row["key"], int(row["step"]), row["field"]] = row
    checked = mismatched = 0
    for key in c["LABELS"]:
        _, beta1, beta2, eps, _ = c["settings"](key)
        old = new = b"".join(c["vector"](SEED, key, 0))
        for n in range(1, 5):
            grad = c["vector"](SEED, key, n)
            cfg = fp.constants(beta1, beta2, n, eps=eps, mode="single")
            old = fp.advance(old, grad, cfg, False, mode="single")
            new = fp.advance(new, grad, cfg, True, mode="single")
            for j, field in enumerate("wmv"):
                part = slice(j * 4 * SIZE, (j + 1) * 4 * SIZE)
                row = expected[key, n, field]
                ok = (
                    hashlib.sha256(new[part]).hexdigest() == row["shared_sha256"]
                    and hashlib.sha256(old[part]).hexdigest() == row["old_sha256"]
                )
                checked += 1
                mismatched += not ok
                if not ok:
                    print("MISMATCH", key, n, field)
    assert checked == len(expected) == 528, (checked, len(expected))
    words = checked * SIZE
    print(f"cases {len(c['LABELS'])}  slices {checked}  words {words:,}  mismatched {mismatched}")
    return mismatched


def verify_challenge108(table=EVIDENCE / "challenge108.tsv"):
    c = load_challenge()
    expected = {}
    with open(table, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            expected[row["key"], int(row["step"]), row["field"]] = row
    checked = mismatched = 0
    for key in c["LABELS"]:
        lr, beta1, beta2, eps, wd = c["settings"](key)
        st_s = st_f = b"".join(c["vector"](SEED, key, 0))
        step = fp.step_f32(0)
        for n in range(1, 5):
            step = fp.next_step(step)
            grad = c["vector"](SEED, key, n)
            cfg_s = fp.constants(beta1, beta2, step, lr=lr, eps=eps, wd=wd, mode="single")
            cfg_f = fp.constants(beta1, beta2, step, lr=lr, eps=eps, wd=wd, mode="foreach")
            st_s = fp.advance(st_s, grad, cfg_s, True, mode="single")
            st_f = fp.advance(st_f, grad, cfg_f, True, mode="foreach")
            for j, field in enumerate("wmv"):
                part = slice(j * 4 * SIZE, (j + 1) * 4 * SIZE)
                row = expected[key, n, field]
                ok = (
                    hashlib.sha256(st_s[part]).hexdigest() == row["single_sha256"]
                    and hashlib.sha256(st_f[part]).hexdigest() == row["foreach_sha256"]
                )
                checked += 1
                mismatched += not ok
                if not ok:
                    print("MISMATCH c108", key, n, field)
    assert checked == len(expected) == 528, (checked, len(expected))
    words = checked * SIZE
    print(f"c108 cases {len(c['LABELS'])}  slices {checked}  words {words:,} (x2 paths)  mismatched {mismatched}")
    return mismatched


def _int_step_constants(a, b, n, lr, eps, wd):
    import struct

    def bits(v):
        return struct.unpack("<I", struct.pack("<f", v))[0]

    t = float(n)
    mix = bits(1 - a)
    complement = fp.fma(mix ^ fp.SIGN, fp.ONE, fp.ONE)
    bc2_sqrt = (1 - b**t) ** 0.5
    return (
        mix,
        complement,
        bits(1 - b),
        bits(b),
        bits(1.0 / bc2_sqrt),
        bits(eps),
        bits(1 - wd * lr),
        bits(-lr / (1 - a**t)),
    )


def verify_nasty108(table=EVIDENCE / "nasty108.tsv"):
    expected = {}
    with open(table, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            expected[row["key"], int(row["update"]), row["field"]] = row
    checked = mismatched = 0
    cross_neg_diffs = 0
    for key in nasty108.LABELS:
        lr, beta1, beta2, eps, wd, start, _ = nasty108.CASES[key]
        st_s = st_f = st_int = b"".join(nasty108.vector(nasty108.SEED, key, 0))
        step = fp.step_f32(start)
        for u in range(1, nasty108.STEPS + 1):
            step = fp.next_step(step)
            grad = nasty108.vector(nasty108.SEED, key, u)
            cfg_s = fp.constants(beta1, beta2, step, lr=lr, eps=eps, wd=wd, mode="single")
            cfg_f = fp.constants(beta1, beta2, step, lr=lr, eps=eps, wd=wd, mode="foreach")
            st_s = fp.advance(st_s, grad, cfg_s, True, mode="single")
            st_f = fp.advance(st_f, grad, cfg_f, True, mode="foreach")
            if key == "cross_2p24":
                cfg_int = _int_step_constants(beta1, beta2, start + u, lr, eps, wd)
                st_int = fp.advance(st_int, grad, cfg_int, True, mode="single")
            for j, field in enumerate("wmv"):
                part = slice(j * 4 * SIZE, (j + 1) * 4 * SIZE)
                row = expected[key, u, field]
                hs = hashlib.sha256(st_s[part]).hexdigest()
                hf = hashlib.sha256(st_f[part]).hexdigest()
                ok = hs == row["single_sha256"] and hf == row["foreach_sha256"]
                if key == "cross_2p24":
                    hi = hashlib.sha256(st_int[part]).hexdigest()
                    ok = ok and hi == row["int_step_single_sha256"]
                    if hs != hi:
                        cross_neg_diffs += 1
                checked += 1
                mismatched += not ok
                if not ok:
                    print("MISMATCH nasty108", key, u, field)
    assert checked == len(expected) == 1296, (checked, len(expected))
    assert cross_neg_diffs > 0, "expected cross_2p24 negative control difference"
    words = checked * SIZE
    print(f"nasty108 cases {len(nasty108.LABELS)}  slices {checked}  words {words:,} (x2 paths)  mismatched {mismatched}")
    return mismatched




def verify_unseen108(table=EVIDENCE / "unseen108.tsv"):
    expected = {}
    with open(table, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            expected[row["key"], int(row["update"]), row["field"]] = row
    checked = mismatched = 0
    for key in nasty108.LABELS:
        lr, beta1, beta2, eps, wd, start, _ = nasty108.CASES[key]
        st_s = st_f = b"".join(nasty108.vector(nasty108.UNSEEN_SEED, key, 0))
        step = fp.step_f32(start)
        for u in range(1, nasty108.STEPS + 1):
            step = fp.next_step(step)
            grad = nasty108.vector(nasty108.UNSEEN_SEED, key, u)
            cfg_s = fp.constants(beta1, beta2, step, lr=lr, eps=eps, wd=wd, mode="single")
            cfg_f = fp.constants(beta1, beta2, step, lr=lr, eps=eps, wd=wd, mode="foreach")
            st_s = fp.advance(st_s, grad, cfg_s, True, mode="single")
            st_f = fp.advance(st_f, grad, cfg_f, True, mode="foreach")
            for j, field in enumerate("wmv"):
                part = slice(j * 4 * SIZE, (j + 1) * 4 * SIZE)
                row = expected[key, u, field]
                ok = (
                    hashlib.sha256(st_s[part]).hexdigest() == row["single_sha256"]
                    and hashlib.sha256(st_f[part]).hexdigest() == row["foreach_sha256"]
                )
                checked += 1
                mismatched += not ok
                if not ok:
                    print("MISMATCH unseen108", key, u, field)
    assert checked == len(expected) == 1296, (checked, len(expected))
    words = checked * SIZE
    print(f"unseen108 cases {len(nasty108.LABELS)}  slices {checked}  words {words:,} (x2 paths)  mismatched {mismatched}")
    return mismatched


def main(table=None, include_round108=True):
    if table is not None:
        mismatched = verify_challenge106(table)
    else:
        mismatched = verify_challenge106()
        if include_round108:
            mismatched += verify_challenge108()
            mismatched += verify_nasty108()
            mismatched += verify_unseen108()
    print("PASS" if mismatched == 0 else "FAIL")
    return 0 if mismatched == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
