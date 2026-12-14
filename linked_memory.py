"""Share TT forward tensors with the scale and read/key VJPs, no CPU re-upload."""

from live_batch import digest
from step_from_tt import require

WIDTH = {"p": 64, "rg": 1, "read": 32, "k": 32, "q": 32, "v": 32, "state": 32}


def combine(rt, cache):
    if list(cache) != ["short", "long"] or any(
        set(branch) != set(WIDTH) for branch in cache.values()
    ):
        raise ValueError("incomplete or reordered forward branches")
    result = {}
    for name, width in WIDTH.items():
        pair = [branch[name] for branch in cache.values()]
        if any(tuple(t.shape) != (1, 4, 64, width) for t in pair):
            raise ValueError(name)
        result[name] = rt.ttnn.tt.concat(pair, dim=1)
    return result


def validate(rt, values, tape, stage):
    if set(values) != set(WIDTH):
        raise ValueError("incomplete forward tensors")
    archive = {}
    for name, width in WIDTH.items():
        x = rt.chips(values[name]).contiguous()
        if x.shape != (1, 8, 64, width):
            raise ValueError(name)
        require(stage + "." + name, x, tape[name])
        archive[name] = x.clone()
    print("RESIDENT", stage, digest(*archive.values()), flush=True)
    return archive
