"""Standalone check: regenerate the 44 challenge cases and replay the bit-exact reference.

Needs only Python 3.10+ (standard library). No GPU, PyTorch, or Tenstorrent software.

It rebuilds every input of the 106th challenge from its fixed seed, runs the
integer-based FP32 model of AdamW (evidence/integer106.py), and compares SHA-256
of every 1,024-word slice with evidence/challenge106.tsv:
  shared_sha256 = what PyTorch CUDA and the TT candidate kernel both produced
  old_sha256    = what the previous TT kernel produced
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


def main(table=EVIDENCE / "challenge106.tsv"):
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
            cfg = fp.constants(beta1, beta2, n, eps=eps)
            old = fp.advance(old, grad, cfg, False)
            new = fp.advance(new, grad, cfg, True)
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
    print("PASS" if mismatched == 0 else "FAIL")
    return 0 if mismatched == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
