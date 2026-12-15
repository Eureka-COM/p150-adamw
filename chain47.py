"""One-chip TT replay. Read only the initial weights and the frozen CUDA gradients."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

from order46 import PADDED, N, checked, order

INPUT_SHA = "4ad724e3bac6a58ad1adb3112d0314402ffcd7cc9b3847b3939253050471c41d"
SHAPE = (1, 1, 448, 448)


def run(path, out, *, integer=False, fused=False):
    if (
        not os.environ.get("TT_METAL_SIMULATOR", "").endswith("/libttsim_bh.so")
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or os.environ.get("TT_METAL_ARCH_NAME") != "blackhole"
        or os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") != "1"
    ):
        raise RuntimeError("expected the Blackhole single-chip simulator")
    inputs = np.frombuffer(checked(path, INPUT_SHA), dtype="<f4").reshape(101, N)

    import torch
    import ttnn as tt

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p150-kernels"))
    from edge_refine import refined_mac
    from fp32_refine import quotient, root

    def host(t):
        x = tt.to_torch(t)
        if tuple(x.shape) != SHAPE or x.dtype != torch.float32:
            raise ValueError("output layout")
        words = x.contiguous().view(-1).numpy()
        if not np.isfinite(words).all() or words[N:].view("u4").any():
            raise ValueError("invalid state or nonzero padding")
        return words.tobytes()

    def put(x):
        return tt.from_torch(
            torch.from_numpy(x).reshape(SHAPE),
            dtype=tt.float32,
            layout=tt.TILE_LAYOUT,
            device=device,
        )

    def upload(a):
        x = np.pad(a, (0, PADDED - N))
        t = put(x)
        if host(t) != x.tobytes():
            raise ValueError("input bits changed")
        return t

    def scalar(value):
        return put(np.full(PADDED, value, dtype=np.float32))

    def sqrt(x):
        if integer:
            from sqrt51 import integer_root

            return integer_root(tt, device, x)
        z = tt.eq(x, 0.0)
        return tt.where(z, x, root(tt, tt.where(z, 1.0, x)))

    def mac(a, b, c):
        return refined_mac(tt, a, b, c)

    def div(a, b):
        return quotient(tt, a, b)

    with (
        (out / "events.txt").open("x") as events,
        (out / "states.bin").open("xb") as states,
    ):
        print("INPUT", INPUT_SHA, file=events, flush=True)
        device = tt.open_device(device_id=0)
        try:
            state = (
                upload(inputs[0]),
                upload(np.zeros(N, "<f4")),
                upload(np.zeros(N, "<f4")),
            )
            for n, g in enumerate(inputs[1:], 1):
                if fused:
                    from adam52 import integer_update

                    state = integer_update(tt, device, n, state, upload(g))
                else:
                    state = order(n, state, upload(g), scalar, mac, sqrt, div)
                # Keep all three device tensors for the next update. The readback
                # below is used only by the offline auditor.
                raw = b"".join(host(t) for t in state)
                states.write(raw)
                states.flush()
                stamp = hashlib.sha256(raw).hexdigest()
                print(
                    "STEP",
                    n,
                    hashlib.sha256(g).hexdigest(),
                    stamp,
                    file=events,
                    flush=True,
                )
                print("SAVED", n, stamp, flush=True)
        finally:
            tt.close_device(device)
        print("DONE 100", file=events, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--integer-root", action="store_true")
    modes.add_argument("--integer-update", action="store_true")
    args = parser.parse_args()
    run(args.inputs, args.out, integer=args.integer_root, fused=args.integer_update)
