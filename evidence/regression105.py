"""Opt in to the frozen candidate for existing AdamW layouts without editing old runs."""

import argparse
from contextlib import contextmanager
from pathlib import Path

from snapshot67 import require, sha

import batch103
import special103
import trajectory104
from boundary105 import writer_source

CANDIDATE = "5e231eb20e6af0be352478dc9185221c4a676c18c644272a7b958c3b7d74d11f"
INPUTS = "c3542d4dc2b70f9adbd11a4a46d12a8c0241a63086d25616877afc0ce4ea5fb2"


@contextmanager
def selected():
    # Previous drivers pin a single writer per process. Restore both on failure.
    writer = writer_source()
    require(sha(writer.encode()) == CANDIDATE, "writer")
    original, pin = special103.source, trajectory104.WRITER
    try:
        special103.source = lambda: writer
        trajectory104.WRITER = CANDIDATE
        yield
    finally:
        special103.source, trajectory104.WRITER = original, pin


def run(mode):
    with selected():
        if mode == "history":
            folder = Path("history")
            folder.mkdir()
            batch103.simulate(folder, extended=True)
        elif mode == "g3":
            raw = Path("inputs.bin").read_bytes()
            require(sha(raw) == INPUTS, "fixed initial weights and gradients")
            trajectory104.run(raw)
        else:
            raise ValueError("mode")
    print("DONE", mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("history", "g3"))
    run(p.parse_args().mode)
