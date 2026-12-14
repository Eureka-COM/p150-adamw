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
        self.forward_weight = None

    def for_forward(self, rt, n, w):
        if (
            rt is not self.rt
            or n != self.next_step
            or n > 100
            or self.pending
            or self.forward_weight is not None
        ):
            raise ValueError("weight order")
        if n == self.first:
            self.forward_weight = rt.rep(w.view(1, 1, 448, 448))
            return "seed", self.forward_weight
        if self.buffers is None:
            raise ValueError("missing optimizer weight")
        self.forward_weight = self.buffers[0]
        return "carry", self.forward_weight

    def acquire(self, rt, n, prev, put):
        if self.rt is not rt or self.next_step != n or self.pending or n > 100:
            raise ValueError("state order")
        self.pending = True
        weight, self.forward_weight = self.forward_weight, None
        if n == self.first:
            if weight is not None:
                return "upload", (weight, put(prev[1]), put(prev[2]))
            return "upload", tuple(put(x) for x in prev)
        values, self.buffers = self.buffers, None
        if values is None or (weight is not None and values[0] is not weight):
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
