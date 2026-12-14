"""Measure how much of a WSL reference trajectory transfers to another CPU."""

import sys
from pathlib import Path

import torch

from g3_two_cpu import cases


def compare(log):
    rows = [
        line.split()
        for line in log.read_text().splitlines()
        if line.startswith("MATCH ")
    ]
    if [int(row[1]) for row in rows] != [*range(1, 101), *range(51, 101)] or rows[
        50:100
    ] != rows[100:]:
        raise ValueError("incomplete trajectory")
    equal = 0
    for (step, *_, loss), record in zip(
        cases(100, with_loss=True), rows[:100], strict=True
    ):
        bits = format(loss.view(torch.int32).item(), "08x")
        print("CPU_LOSS", step, bits, record[2])
        equal += bits == record[2]
    print("CPU_LOSS_MATCH", equal, 100)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
