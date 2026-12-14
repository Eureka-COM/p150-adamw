"""Replay WSL reference operands to isolate rounding errors before feedback."""

import torch

from g3_gradient import words
from g3_two_cpu import cases
from g3_update import N
from mojo_update import compensated_mac

from edge_refine import refined_mac  # isort: skip


def probe():
    total = 0
    for step, _, m, v, g, _, after in cases(100):
        m_args = (torch.tensor(0.1), g - m, m)
        v_args = (g * 0.01, g, v * 0.99)
        for field, args in (("m", m_args), ("v", v_args)):
            ref = after[field][:N]
            plain = compensated_mac(*args)[:N]
            fixed = refined_mac(torch, *args)[:N]
            good, first = words(plain, ref)
            strict, second = words(fixed, ref)
            if not good.all() or not strict.all():
                print(
                    "DIFF",
                    step,
                    field,
                    int(good.sum()),
                    first,
                    int(strict.sum()),
                    second,
                    flush=True,
                )
            total += int((~good).sum())
            if not strict.all():
                raise ValueError("refinement")
    print("DONE reference replay", total, flush=True)


if __name__ == "__main__":
    probe()
