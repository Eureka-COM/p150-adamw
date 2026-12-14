"""Prepare only inputs for a TT replay. Audit TT results separately from the saved CUDA files."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load

from order46 import KEYS, MANIFEST, PADDED, N, checked, valid

COUNT = 100
WORDS = N * (COUNT + 1)
PIN = "4ad724e3bac6a58ad1adb3112d0314402ffcd7cc9b3847b3939253050471c41d"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source(folder):
    manifest = checked(folder / "SHA256SUMS", MANIFEST)
    pins = {
        name: stamp
        for stamp, name in (line.split() for line in manifest.decode().splitlines())
    }
    if len(pins) != 105:
        raise ValueError("manifest")

    def fetch(name):
        return checked(folder / name, pins[name])

    layout = json.loads(fetch("layout.json"))
    initial = load(fetch("inputs.safetensors"))
    weights = []
    spans = {}
    offset = 0
    for name, shape in layout:
        a = valid(initial["state." + name], tuple(shape))
        weights.append(a.tobytes())
        spans[name] = slice(offset, offset + a.size)
        offset += a.size
    if len(spans) != 21 or offset != N:
        raise ValueError("layout")

    def rows():
        for n in range(1, COUNT + 1):
            row = load(fetch(f"step{n}.safetensors"))
            if set(row) != {"out", "loss", "dx", "g", *KEYS} | (
                {"h"} if n == 1 else set()
            ):
                raise ValueError(f"fields at step {n}")
            for k in ("g", *KEYS):
                valid(row[k], (N,))
            yield n, row

    return b"".join(weights), spans, rows()


def pack(folder, out):
    w, _, rows = source(folder)
    packed = bytearray(w)
    print("INIT", N, sha(w), flush=True)
    for n, row in rows:
        grad = row["g"].tobytes()
        packed.extend(grad)
        print("GRAD", n, N, sha(grad), flush=True)
    if len(packed) != WORDS * 4 or sha(packed) != PIN:
        raise ValueError(f"pack size or digest: {len(packed)} {sha(packed)}")
    with out.open("xb") as f:
        f.write(packed)
    checked(out, PIN)
    print("PACKED", COUNT, len(packed), PIN)


def inspect_inputs(folder, path):
    """Check the historical file at each position, independently of the exporter."""
    raw = memoryview(checked(path, PIN))
    w, spans, rows = source(folder)
    if len(raw) != 4 * WORDS or raw[: 4 * N] != w:
        raise ValueError("initial weights")
    slots = 0
    distinct = set()
    for n, row in rows:
        start = n * 4 * N
        frame = raw[start : start + 4 * N]
        distinct.add(sha(frame))
        for name, span in spans.items():
            if frame[4 * span.start : 4 * span.stop] != row["g"][span].tobytes():
                raise ValueError(f"gradient {n} {name}")
            slots += 1
    if slots != COUNT * 21 or len(distinct) != COUNT:
        raise ValueError("gradient coverage")
    print("INPUTS ONLY", len(spans), slots, len(distinct), COUNT * N, len(raw), PIN)


def audit(folder, run):
    # The probe is finished before any reference states are opened.
    from chain47 import INPUT_SHA
    from envelope47 import validate

    if INPUT_SHA != PIN:
        raise ValueError("wrong input version")
    events = validate(run, PIN)
    _, spans, rows = source(folder)
    hits = 0
    mismatches = 0
    with (run / "states.bin").open("rb") as f:
        for n, ref in rows:
            block = f.read(3 * 4 * PADDED)
            if (
                len(block) != 3 * 4 * PADDED
                or events[n] != f"STEP {n} {sha(ref['g'].tobytes())} {sha(block)}"
            ):
                raise ValueError(f"step order or corrupt state {n}")
            state = np.frombuffer(block, dtype="<f4").reshape(3, PADDED)
            valid(state, (3, PADDED))
            if state[:, N:].view("u4").any():
                raise ValueError(f"padding {n}")
            for key, a in zip(KEYS, state, strict=True):
                left = a[:N].view("u4")
                right = ref[key].view("u4")
                bad = left != right
                for param, span in spans.items():
                    errors = np.flatnonzero(bad[span])
                    if errors.size:
                        i = span.start + int(errors[0])
                        print(
                            "BAD",
                            n,
                            key,
                            param,
                            errors.size,
                            i,
                            f"{left[i]:08x}/{right[i]:08x}",
                        )
                    else:
                        hits += 1
                print("STATE", n, key, N - int(bad.sum()), N)
                mismatches += int(bad.sum())
        if f.read(1):
            raise ValueError("trailing states")
    if mismatches or hits != COUNT * 3 * 21:
        raise ValueError(f"{mismatches} words differ, {hits} exact groups")
    print("PASS TT archived CUDA gradients", COUNT, hits, COUNT * 3 * N)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("pack", "inspect", "audit"))
    p.add_argument("capture", type=Path)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    {"pack": pack, "inspect": inspect_inputs, "audit": audit}[args.action](
        args.capture, args.path
    )
