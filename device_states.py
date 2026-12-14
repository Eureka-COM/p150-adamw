"""Keep AdamW inputs in TT DRAM between updates on the same runtime."""

import torch


class DeviceStates:
    def __init__(self, rt, first):
        if not 1 <= first <= 100:
            raise ValueError("state start")
        self.rt = rt
        self.first = self.next_step = first
        self.pending = False
        self.buffers = None

    def acquire(self, rt, n, prev, put):
        if self.rt is not rt or self.next_step != n or self.pending or n > 100:
            raise ValueError("state order")
        self.pending = True
        if n == self.first:
            return "upload", tuple(put(x) for x in prev)
        values, self.buffers = self.buffers, None
        if values is None:
            raise ValueError("missing TT state")
        return "carry", values

    def store(self, rt, n, values):
        if self.rt is not rt or self.next_step != n or not self.pending:
            raise ValueError("state write")
        if (
            len(values) != 3
            or len({id(t) for t in values}) != 3
            or any(
                isinstance(x, torch.Tensor) or tuple(x.shape) != (1, 1, 448, 448)
                for x in values
            )
        ):
            raise ValueError("state geometry")
        self.buffers = tuple(values)
        self.pending = False
        self.next_step += 1
