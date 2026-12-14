"""Continue a saved update, pin the previous record against the historical trajectory."""

import argparse
from pathlib import Path

from linked_memory import combine, validate
from live_batch import (
    capture,
    digest,
    factory_for,
    front,
    open_device,
    read_state,
    save,
)
from live_reverse import backward, source
from live_update import match
from live_update import run as update
from updated_core import run as memory


def resume(previous, n):
    if not 3 <= n <= 100:
        raise ValueError("step range")
    record = source(previous)
    states = {k: record[k] for k in ("w", "m", "v")}
    match(n - 1, record["loss"], record["g"], states)
    return read_state(previous, digest(*states.values()))


def run(rt, n, previous, folder):
    state = resume(previous, n)
    make = factory_for(state[0])
    print("BEGIN LINKED", n, flush=True)
    cache = {}
    cores, window = memory(rt, make, n, cache=cache, retain_scan=True)
    resident = combine(rt, cache)
    # Retain the original device tensor rather than the reconstructed pair.
    resident["state"] = window.state
    fields = validate(rt, resident, capture(n, factory=make), "produce")
    save(folder / "forward.safetensors", dict(cores=cores, **fields))
    first = front(rt, n, make, cores=cores, resident=resident)
    save(folder / "front.safetensors", first)
    backward(rt, n, make, first, folder, resident=resident, window=window)
    update(
        rt,
        n,
        state,
        first,
        source(folder / "back.safetensors"),
        folder,
        device_loss=True,
    )
    print("DONE LINKED", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("previous", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("n", type=int)
    args = ap.parse_args()
    rt = open_device()
    try:
        run(rt, args.n, args.previous, args.folder)
    finally:
        rt.close()
