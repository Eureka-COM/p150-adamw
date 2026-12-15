"""Trace the actual G3 upload and gradient bits without modifying the pinned driver."""

import argparse
import os
import sys
from pathlib import Path

import stream99
from block65 import PARAMS
from snapshot67 import SIZE, require, sha, split

import adam52
import boundary105
import integration106 as tests
import pages85
import tiled66
from paired106 import WARM
from regression105 import CANDIDATE


def inputs(n, fixture, snapshot):
    require(sha(fixture) == tests.FIXTURE, "fixture")
    if n == 2:
        require(sha(snapshot) == WARM and len(snapshot) == 3 * SIZE, "checkpoint")
        state = split(snapshot)
    else:
        require(n == 1 and snapshot == b"", "first")
        before = stream99.PIN
        try:
            stream99.PIN = tests.FIXTURE
            state = stream99.initial(fixture)
        finally:
            stream99.PIN = before
    return [
        *stream99.batch(fixture, n).items(),
        *(
            (f"{k}.{label}", bank[k])
            for label, bank in zip("wmv", state, strict=True)
            for k in PARAMS
        ),
    ]


def check(label, data, want):
    require(data == want, "transfer " + label)
    return f"READ {label} {len(data) // 4} {sha(data)}"


def trace_device(n):
    import device88
    import torch
    import ttnn as tt
    import whole96

    fixture = Path("new.safetensors").read_bytes()
    snapshot = Path("warm.bin").read_bytes() if n == 2 else b""
    todo = inputs(n, fixture, snapshot)
    require(len(todo) == 65 and sum(len(v) for _, v in todo) == 4 * 616312, "coverage")
    writer = boundary105.writer_source()
    require(sha(writer.encode()) == CANDIDATE, "source")
    upload = tt.from_torch
    count = 0

    def checked(v, *args, **kw):
        nonlocal count
        label, want = todo[count]
        require(
            v.dtype == torch.float32 and v.contiguous().numpy().tobytes() == want,
            "host " + label,
        )
        target = upload(v, *args, **kw)
        result = tt.to_torch(target)
        require(
            result.dtype == torch.float32 and result.shape == v.shape,
            "shape/type " + label,
        )
        print(check(label, result.contiguous().numpy().tobytes(), want), flush=True)
        count += 1
        return target

    old = tiled66.source, adam52.coefficients, pages85.capture, stream99.PIN

    def capture(lines):
        cores, config = old[2](lines)
        config[1] = tests.coeff(1)
        return cores, config

    try:
        tt.from_torch = checked
        if n == 2:
            tests.second()
        else:
            tiled66.source = lambda: writer
            adam52.coefficients = tests.coeff
            pages85.capture = capture
            stream99.PIN = tests.FIXTURE
            print("ABSOLUTE", 1, tests.FIXTURE, CANDIDATE, *tests.coeff(1))
            device88.run(
                Path("new.safetensors"),
                1,
                Path("output"),
                whole96,
                varying=True,
                second=True,
            )
        require(count == len(todo), "missing transfer")
    finally:
        tt.from_torch = upload
        tiled66.source, adam52.coefficients, pages85.capture, stream99.PIN = old
    print("CHECKED", n, count)


def modules():
    base = Path(os.environ["FEATURES"]).resolve()
    model = Path(os.environ["MODEL"]).resolve()
    paths = {}
    for mod in tuple(sys.modules.values()):
        # PyTorch namespaces can advertise synthetic relative names such as
        # _ops.py. Project files have absolute origins in this launcher.
        name = vars(mod).get("__file__") if hasattr(mod, "__dict__") else None
        if not isinstance(name, str) or not Path(name).is_absolute():
            continue
        path = Path(name).resolve()
        if path.is_relative_to(base):
            rel = str(path.relative_to(base))
            if not rel.startswith(("p150-", "logs/")):
                continue
        elif path.is_relative_to(model):
            rel = "model/" + str(path.relative_to(model))
        elif path.parent == Path.cwd():
            rel = "worker/" + path.name
        else:
            continue
        paths[rel] = sha(path.read_bytes())
    with Path("loaded.sha256").open("x") as out:
        for rel in sorted(paths):
            print(paths[rel] + "  " + rel, file=out)
    print("MODULES", len(paths), sha(Path("loaded.sha256").read_bytes()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", choices=("1", "2", "gpu"))
    job = p.parse_args().run
    if job == "gpu":
        tests.gpu(
            Path(os.environ["FEATURES"]) / "logs/g345-5090-222419/inputs.safetensors"
        )
    else:
        trace_device(int(job))
    modules()
    print("FINISHED", job)
