"""Produce checksums from historical CPU state files, never from the TT run."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from audit_live import FIELDS, HERE, N, check, digest, sha, spans, state_hash
from profile_replay import CASES, KERNELS

# isort: split
from sqrt_profile import Profile


def create(base):
    saved = (HERE.parent / "p150-distributed/cpu23.tsv").read_text().splitlines()
    check(len(saved) == 98, "table")
    archive = (HERE / "cpu22.log").read_text().splitlines()
    profile = Profile((KERNELS / "wsl_sqrt26.bin").read_bytes())
    layout = spans()
    for n in range(-1, 101):
        if n <= 1:
            fixture, expected = CASES[1 if n == 0 else 0]
            path = base / "series19/records" / fixture / "result.safetensors"
        elif n == 2:
            path = base / "series20/records/g320-update-132359/result.safetensors"
            expected = (
                "fff88814cabcbad8248fbf1de0cedc6f22db9631c6f10c16a82a5e6123cc423a"
            )
        else:
            path = base / f"g323-cpu-152810/step{n}/result.safetensors"
            step, _, expected = saved[n - 3].split()
            check(int(step) == n, "order")
        check(sha(path) == expected, "source digest")
        d = load_file(path)
        state = state_hash(d)
        if n > 0:
            check(archive[2 * n - 1] == f"STATE {n} " + state, "historical state")
            if n > 1:
                check(
                    archive[2 * n - 2].endswith(
                        " " + digest(d["loss"], d["g"], *(d[k] for k in FIELDS))
                    ),
                    "gradient",
                )
        native = torch.cat([d["v"][i:j].sqrt() for i, j in layout.values()])
        portable = profile.apply(d["v"][:N])
        check(
            torch.equal(portable.view(torch.int32), native.view(torch.int32)),
            "profile vs WSL",
        )
        label = f"first{n + 2}" if n <= 0 else f"step{n}"
        print("ROOTREF", label, expected, digest(native), state, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    torch.set_num_threads(1)
    create(p.parse_args().base)
