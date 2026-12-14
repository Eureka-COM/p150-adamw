"""Expand the two explicit AdamW scalars from finite TT weights without host tensors."""

import struct


def coefficients(n):
    if not 1 <= n <= 100:
        raise ValueError("AdamW step")
    return 1 - 0.9, (1 - 0.99**n) ** 0.5


class DeviceConstants:
    def __init__(self, like, n):
        self.expected = coefficients(n)
        self.n = n
        self.zero = like * 0.0
        self.used = 0

    def __call__(self, value):
        if self.used >= 2 or value != self.expected[self.used]:
            raise ValueError("coefficient order")
        self.used += 1
        return self.zero + value

    def finish(self):
        if self.used != 2:
            raise ValueError("coefficient count")
        print("SCALARS", self.n, struct.pack(">ff", *self.expected).hex(), flush=True)
