"""Replay WSL screen failures with the actual TT dot, including an adjacent control."""

import argparse
from pathlib import Path

import torch

from ffn_limits import operands, product
from g3_two_cpu import cases
from live_batch import digest, factory_for, open_device, save
from live_update import match
from step_from_tt import require, words

# isort: split
from ffn_cases import capture
from hybrid_block import dot
from projection_bits import compensated_mac, refined_mac


def examples():
    groups = {64: [], 128: [], 256: []}
    for n, w, _, _, g, _, after, loss in cases(100, with_loss=True):
        match(n, loss, g, after)
        t = capture(n, factory=factory_for(w))
        pairs = operands(t)
        for name, (a, b, ref, split) in pairs.items():
            actual = product(a, b, split=split)
            eq, _ = words(actual, ref)
            for idx in (~eq).nonzero().flatten().tolist():
                i, j = divmod(idx, b.shape[1])
                if name == "down":
                    other = t["residual"][0]
                elif name in ("left", "right"):
                    other = pairs["left" if name == "right" else "right"][2]
                else:
                    other = torch.zeros_like(ref)
                print(
                    "POSITION",
                    n,
                    name,
                    idx,
                    "masked"
                    if (actual + other)[i, j] == (ref + other)[i, j]
                    else "visible",
                    flush=True,
                )
                for col in (j, j ^ 1):
                    groups[a.shape[1]].append(
                        (a[i], b[:, col], ref[i, col], actual[i, col])
                    )
    return groups


def run(rt, folder):
    output = {}
    for k, rows in examples().items():
        if not rows:
            raise ValueError("missing counterexample")
        a, b, gold, screen = [torch.stack(items) for items in zip(*rows, strict=True)]
        print("PAIRS", k, len(rows), digest(a, b), flush=True)
        x = rt.rep(a.reshape(1, 1, len(rows), k))
        y = rt.rep(b.T.contiguous().reshape(1, 1, k, len(rows)))
        output[f"a{k}"], output[f"b{k}"], output[f"ref{k}"] = a, b, gold
        for tag, op in (
            ("before", compensated_mac),
            ("after", lambda u, v, z: refined_mac(rt.ttnn.tt, u, v, z)),
        ):
            result = dot(rt, x, y, f"{tag}.{k}", split=k == 256, mac=op)
            val = rt.chips(result)[0, 0].diagonal().contiguous().clone()
            check = screen if tag == "before" else gold
            eq, _ = words(val, gold)
            print(
                "COUNTER",
                tag,
                k,
                int(eq[::2].sum()),
                int(eq[1::2].sum()),
                len(rows) // 2,
                flush=True,
            )
            require(f"{tag}.{k}", val, check)
            output[tag + str(k)] = val
    save(folder / "dots.safetensors", output)
    print("DONE COUNTER", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    rt = open_device()
    try:
        run(rt, args.folder)
    finally:
        rt.close()
