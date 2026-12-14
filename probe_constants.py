"""Check scalar promotion for the two explicit AdamW constants on all 100 steps."""

import torch

from audit_live import digest
from device_constants import DeviceConstants, coefficients
from live_batch import PADDED, open_device


def expand(rt, like, n):
    const = DeviceConstants(like, n)
    values = tuple(const(x) for x in coefficients(n))
    const.finish()
    return values


def check(rt):
    x = torch.linspace(-1.0, 1.0, PADDED).reshape(1, 1, 448, 448)
    x.flatten()[:2] = torch.tensor([-0.0, 0.0])
    like = rt.rep(x)
    for n in range(1, 101):
        result = expand(rt, like, n)
        for j, (v, c) in enumerate(zip(result, coefficients(n), strict=True)):
            value = rt.chips(v)
            ref = torch.full_like(x, c)
            if (
                value.dtype != torch.float32
                or value.shape != x.shape
                or not torch.equal(value.view(torch.int32), ref.view(torch.int32))
            ):
                raise ValueError((n, j, value.flatten()[0], ref.flatten()[0]))
        print(
            "CONSTANTS",
            n,
            2 * PADDED,
            digest(*(rt.chips(v) for v in result)),
            flush=True,
        )
    print("PASS CONSTANTS 100", flush=True)


if __name__ == "__main__":
    rt = open_device()
    try:
        check(rt)
    finally:
        rt.close()
