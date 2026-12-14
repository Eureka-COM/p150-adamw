"""Use the TT data-movement root for AdamW with fixed, previously saved gradients."""

import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_live import digest, sha, spans, state_hash
from live_update import PADDED, N, match, open_device, update_tensors
from profile_replay import CASES

# isort: split
from profile_tt import Root

from step_from_tt import finish_first, first_moments, require


def run(rt, base, count):
    root = Root(rt.device)
    tt = rt.ttnn.tt

    def put(x):
        return rt.rep(x.expand(PADDED).contiguous().reshape(1, 1, 448, 448))

    def get(t):
        return rt.chips(t).flatten().clone()

    def const(x):
        return put(torch.tensor(x, dtype=torch.float32))

    def check(label, state, record, roots):
        for key, t in zip(("w", "m", "v"), state, strict=True):
            require(label + "." + key, t[:N], record[key][:N])
            if t[N:].view(torch.int32).any():
                raise ValueError("padding")
        radical = get(roots)
        ref = torch.cat([state[2][a:b].sqrt() for a, b in spans().values()])
        require(label + ".sqrt", radical[:N], ref)
        if radical[N:].view(torch.int32).any():
            raise ValueError("root padding")
        print("DIGEST", label, digest(radical[:N]), digest(*state), flush=True)

    def case(n):
        name, stamp = CASES[n - 1]
        path = base / "series19/records" / name / "result.safetensors"
        if sha(path) != stamp:
            raise ValueError("historical fixture")
        return load_file(path)

    for n in (1, 2):
        r = case(n)
        print("FIRST", n, flush=True)
        m, v = first_moments(put(r["g"]))
        roots = root(v)
        _, w = finish_first(tt, put, put(r["initial"]), m, roots)
        check(f"first{n}", [get(x) for x in (w, m, v)], r, roots)
    print("PASS FIRST 2", flush=True)
    if not count:
        return
    first = case(1)
    w = put(first["initial"])
    m, v = const(0.0), const(0.0)
    for n in range(1, count + 1):
        if n == 1:
            r = first
        elif n == 2:
            r = load_file(
                base / "series20/records/g320-update-132359/result.safetensors"
            )
        else:
            r = load_file(base / f"g323-cpu-152810/step{n}/result.safetensors")
        held = []

        def device_root(t, held=held):
            y = root(t)
            held.append(y)
            return y

        print("UPDATE", n, flush=True)
        w, m, v = update_tensors(tt, n, w, m, v, put(r["g"]), const, device_root)
        state = [get(x) for x in (w, m, v)]
        check(f"step{n}", state, r, held[0])
        actual = dict(zip(("w", "m", "v"), state, strict=True))
        if n > 1:
            match(n, r["loss"], r["g"], actual)
        print("CONFIRMED", n, state_hash({**actual, "g": r["g"]}), flush=True)
    print("PASS CHAIN", count, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    rt = open_device()
    try:
        run(rt, Path(sys.argv[1]), int(sys.argv[2]))
    finally:
        rt.close()
