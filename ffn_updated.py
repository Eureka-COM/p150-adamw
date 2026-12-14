"""Retest a selected FFN with a CPU residual and a pinned, updated weight vector."""

import argparse

from g3_two_cpu import cases
from live_batch import factory_for, open_device
from live_update import match

# isort: split
from ffn_backward import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", type=int, choices=range(1, 101))
    n = ap.parse_args().step
    for i, w, _, _, g, _, after, loss in cases(n, with_loss=True):
        match(i, loss, g, after)
        if i == n:
            rt = open_device()
            try:
                run(rt, n, factory=factory_for(w))
            finally:
                rt.close()
