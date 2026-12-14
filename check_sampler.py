"""Replay the synthetic target stream used by the saved MosaicBlock training probe."""

import sys
from pathlib import Path
import torch
from safetensors.torch import load_file


def verify(folder):
    files = sorted(folder.glob("*.safetensors"), key=lambda p: int(p.stem))
    if [int(p.stem) for p in files] not in ([2, 3], list(range(12, 25))):
        raise ValueError("checkpoint coverage")
    gen = torch.Generator().manual_seed(150)
    for _ in range(int(files[0].stem) - 1):
        torch.randn((1, 64, 128), generator=gen)
    previous = None
    for file in files:
        row = load_file(str(file))
        step = int(file.stem)
        if int(row["step"]) != step or int(row["next_batch"]) != step:
            raise ValueError("cursor")
        expected = torch.randn((1, 64, 128), generator=gen) * 0.001 + 0.001 * (step - 1)
        torch.testing.assert_close(row["target"], expected, atol=0, rtol=0)
        if previous is not None:
            restored = torch.Generator().set_state(previous)
            actual = torch.randn((1, 64, 128), generator=restored) * 0.001 + 0.001 * (
                step - 1
            )
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        previous = row["rng"]
        if not torch.equal(previous, gen.get_state()):
            raise ValueError("wrong RNG state")
        loss = (row["output"] - row["target"]).square().mean()
        torch.testing.assert_close(row["loss"], loss, atol=0, rtol=0)
    print("PASS saved batch cursor, RNG, target and loss", len(files))


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
