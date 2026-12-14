"""Recheck series 20 operation records, including the expected failed run."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_live import HERE, check, filtered, record, same, sha


def fixture(logs, role, name):
    lines, folder = record(logs, role)
    file = folder / (name + ".safetensors")
    check(filtered(lines, "FILE ") == [f"FILE {file.name} {sha(file)}"], role)
    data = load_file(file)
    for t in data.values():
        check(t.dtype == torch.float32 and torch.isfinite(t).all(), name)
    return data


def diffs(x, y):
    check(x.shape == y.shape == (1, 1, 800, 64), "shape")
    return (x.view(torch.int32) != y.view(torch.int32)).reshape(100, 512).sum(1)


def audit(logs):
    rows = filtered((HERE / "series16.log").read_text().splitlines(), "MATCH ")[:100]
    check(len(rows) == 100, "baseline")
    for role in ("fixed", "loss", "key", "sweep2"):
        lines, _ = record(logs, role)
        check(filtered(lines, "MATCH ") == rows, role)
    (path,) = logs.glob("g320-bulk-*.log")
    bulk = path.read_text().splitlines()
    check(
        filtered(bulk, "EXIT ") == ["EXIT 1"]
        and bulk[-1] == "EXIT 1"
        and filtered(bulk, "ValueError:") == ["ValueError: group.100.sigmoid"],
        "negative control",
    )
    check(filtered(bulk, "MATCH ") == rows, "original trajectory")
    expected = []
    corrected = []
    for i in range(4, 101, 4):
        expected.append(f"EXACT group.{i}.prob 131072 131072 -")
        for key in ("silu", "sigmoid"):
            expected.append(f"EXACT group.{i}.{key} 65536 65536 -")
            corrected.append(f"EXACT new.{i}.{key} 65536 65536 -")
    expected[-1] = "EXACT group.100.sigmoid 65535 65536 36405 3e3d53d4 vs 3e3d53d5"
    check(filtered(bulk, "EXACT group.") == expected, "original operation count")
    fixed, _ = record(logs, "fixed")
    check(
        filtered(fixed, "EXACT new.") == corrected and "DONE FFN GROUPS" in fixed,
        "retest",
    )
    r = fixture(logs, "round", "round")
    for op in ("old", "new"):
        same(r[op + "exp"], r["exp"], "exp")
        same(r[op + "den"], 1 + r["exp"], "den")
        check(
            (r[op + "sigmoid"].view(torch.int32) != r["target"].view(torch.int32))
            .flatten()
            .nonzero()
            .flatten()
            .tolist()
            == [36405],
            "counterexample",
        )
    gate = fixture(logs, "sweep2", "gates")
    arm = fixture(logs, "arm", "arm")
    old = diffs(gate["target"], gate["observed"])
    check(old.sum() == 16 and old.count_nonzero() == 14, "old gate")
    same(gate["target"], arm["gate"], "new gate")
    grid = fixture(logs, "context2", "grid")
    same(grid["target"], grid["actual"], "extra operands")
    check(grid["actual"].numel() == 32768, "extra count")
    loss = fixture(logs, "loss", "loss")
    same(loss["device"], loss["gold"], "loss")
    same(loss["live"], loss["gold"][:2], "output replay")
    check(
        [f"{t:08x}" for t in loss["gold"].view(torch.int32).tolist()]
        == [row.split()[2] for row in rows],
        "loss trace",
    )
    keys = fixture(logs, "key", "keys")
    stats = [
        diffs(keys[k], keys["target"]) for k in ("native", "sleef", "precise", "arm")
    ]
    check(
        [51200 - int(d.sum()) for d in stats] == [48346, 46517, 50712, 50705]
        and all(d.min() > 0 for d in stats),
        "key control",
    )
    print(
        "batch\tmse_bits\told_gate_diff\tarm_gate_diff\told_ffn_sigmoid_diff\tfixed_ffn_sigmoid_diff\tkey_native_diff\tkey_sleef_diff\tkey_precise_diff\tkey_arm_diff"
    )
    for i, row in enumerate(rows):
        print(
            i + 1,
            row.split()[2],
            int(old[i]),
            0,
            int(i == 98),
            0,
            *(int(d[i]) for d in stats),
            sep="\t",
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", type=Path)
    torch.set_num_threads(1)
    audit(ap.parse_args().logs)
