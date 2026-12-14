"""Single-process G3 step, from the previous TT state to a verified new state."""

import argparse
from pathlib import Path

from live_batch import FIRST, factory_for, front, open_device, read_state, save
from live_reverse import backward, source
from live_update import run as update
from updated_core import run as memory

SECOND = "6fc1fc855bd7983e7e471bfa8fc1e13360a7ad94157109c4ed7a37bb6bf852c3"


def run(rt, step, previous, folder):
    if step not in (2, 3):
        raise ValueError("only step 2 and 3 have pinned initial states")
    state = read_state(previous, FIRST if step == 2 else SECOND)
    make = factory_for(state[0])
    print("CONNECTED", step, flush=True)
    cores = memory(rt, make, step)
    save(folder / "cores.safetensors", {"cores": cores})
    first = front(rt, step, make, cores=cores)
    save(folder / "front.safetensors", first)
    backward(rt, step, make, first, folder)
    update(rt, step, state, first, source(folder / "back.safetensors"), folder)
    print("DONE CONNECTED", step, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("previous", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("step", type=int, choices=(2, 3))
    args = cli.parse_args()
    device = open_device()
    try:
        run(device, args.step, args.previous, args.folder)
    finally:
        device.close()
