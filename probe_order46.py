"""Opt-in Blackhole simulator probe for the archived G3 optimizer only."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

from order46 import KEYS, PADDED, N, archive, cases, compare, order


def run(logs):
    if (
        not os.environ.get("TT_METAL_SIMULATOR", "").endswith("/libttsim_bh.so")
        or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or os.environ.get("TT_METAL_ARCH_NAME") != "blackhole"
        or os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") != "1"
    ):
        raise RuntimeError(
            "only enabled for the isolated Blackhole single-chip simulator"
        )
    _, w, saved, cuda = archive(logs)
    import torch
    import ttnn as tt

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p150-kernels"))
    from edge_refine import refined_mac
    from fp32_refine import quotient, root

    device = tt.open_device(device_id=0)
    try:

        def put(words):
            host = torch.from_numpy(words.copy()).reshape(1, 1, 448, 448)
            return tt.from_torch(
                host, dtype=tt.float32, layout=tt.TILE_LAYOUT, device=device
            )

        def upload(label, x):
            words = np.pad(x, (0, PADDED - N))
            t = put(words)
            compare("upload." + label, tt.to_torch(t).flatten().numpy(), words)
            return t

        def scalar(value):
            return put(np.full(PADDED, value, dtype=np.float32))

        def sqrt(x):
            zero = tt.eq(x, 0.0)
            safe = tt.where(zero, 1.0, x)
            return tt.where(zero, x, root(tt, safe))

        def fma(a, b, c):
            return refined_mac(tt, a, b, c)

        def div(a, b):
            return quotient(tt, a, b)

        failures = []
        for label, initial, steps in cases(w, saved, cuda):
            state = tuple(
                upload(label + "." + k, x) for k, x in zip(KEYS, initial, strict=True)
            )
            for n, g, ref in steps:
                key = f"tt.{label}.{n}."
                state = order(n, state, upload(key + "g", g), scalar, fma, sqrt, div)
                for k, t in zip(KEYS, state, strict=True):
                    result = tt.to_torch(t).flatten().numpy()
                    if result.shape != (PADDED,) or result[N:].view("u4").any():
                        raise ValueError(key + k + " padding or length")
                    if compare(key + k, result[:N], ref[k], None):
                        failures.append(key + k)
        if failures:
            raise ValueError("archive mismatch: " + ", ".join(failures))
    finally:
        tt.close_device(device)
    print("PASS TT archived gradients only", 4, 3 * N)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    run(parser.parse_args().logs)
