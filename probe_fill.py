"""Compare logical tensor words and padded storage on Blackhole ttsim."""

import torch

from live_batch import digest, open_device

# isort: split
from device_fill import generate


def main(rt):
    shapes = (
        (1, 1, 64, 544),
        (1, 4, 64, 1),
        (1, 8, 1, 3),
        (1, 16, 32, 32),
        (1, 8, 31, 32),
        (2, 2, 33, 65),
        (1, 1, 17, 15),
        (1, 1, 1, 1),
    )
    cases = (
        0.0,
        -0.0,
        1.0,
        -1.428606765330187e-6,
        2.0**-149,
        torch.finfo(torch.float32).max,
    )
    total = count = padding = 0
    for shape in shapes:
        for v in (*cases, None):
            lower = v is None
            val = 1.0 if lower else v
            y = generate(rt, shape, val, lower)
            gold = torch.full(shape, val, dtype=torch.float32)
            if lower:
                gold = gold.tril()
            actual = rt.chips(y)
            if actual.dtype != torch.float32 or not torch.equal(
                actual.view(torch.int32), gold.view(torch.int32)
            ):
                raise ValueError((shape, v, actual.flatten()[:3]))
            view = y.reshape(y.padded_shape)
            if view.buffer_address() != y.buffer_address():
                raise ValueError("expected an alias of the physical pages")
            padded = rt.chips(view)
            expected = torch.nn.functional.pad(
                gold, (0, -shape[-1] % 32, 0, -shape[-2] % 32)
            )
            if padded.dtype != torch.float32 or not torch.equal(
                padded.view(torch.int32), expected.view(torch.int32)
            ):
                raise ValueError(("padding", shape, v))
            padding += padded.numel() - gold.numel()
            count += 1
            total += gold.numel()
            print(
                "FILL CHECK",
                count,
                gold.numel(),
                digest(actual),
                digest(padded),
                flush=True,
            )
    print("PASS FILL", count, total, padding, flush=True)


if __name__ == "__main__":
    rt = open_device()
    try:
        main(rt)
    finally:
        rt.close()
