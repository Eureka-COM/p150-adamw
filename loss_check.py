"""Test the reduction on archived TT outputs and separately on 100 CPU batches."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from g3_two_cpu import cases
from live_batch import factory_for, open_device, save, stack_study
from live_reverse import source
from live_update import match
from step_from_tt import require, words

# isort: split
from ordered_loss import cascade


class Ops:
    reshape = staticmethod(torch.reshape)

    @staticmethod
    def slice(x, lo, hi, stride):
        return x[tuple(slice(a, b, c) for a, b, c in zip(lo, hi, stride, strict=True))]


def generate():
    outputs, targets, losses = [], [], []
    for n, w, _, _, g, _, after, loss in cases(100, with_loss=True):
        match(n, loss, g, after)
        layers, ctx, x = factory_for(w)(None)
        inputs, y = stack_study.batch(x, n)
        out = layers[0](inputs, ctx).detach()
        require(f"baseline.{n}", F.mse_loss(out, y), loss)
        outputs.append(out)
        targets.append(y)
        losses.append(loss)
    return torch.stack(outputs, 1), torch.stack(targets, 1), torch.stack(losses)


def main(folder, archive):
    out, target, loss = generate()
    fake = SimpleNamespace(ttnn=SimpleNamespace(tt=Ops))
    widths = []
    for width in (8, 16):
        calc = cascade(fake, out, target, width).flatten()
        eq, first = words(calc, loss)
        print("WIDTH", width, int(eq.sum()), eq.numel(), first, flush=True)
        if eq.all():
            widths.append(width)
    if not archive:
        return
    (width,) = widths
    rt = open_device()
    try:
        batches = []
        for i in range(0, 100, 10):
            x, y = [rt.rep(t[:, i : i + 10].contiguous()) for t in (out, target)]
            value = rt.chips(cascade(rt, x, y, width)).flatten().clone()
            require(f"loss.{i + 1}-{i + 10}", value, loss[i : i + 10])
            batches.append(value)
        actual = torch.cat(batches)
        saved = []
        for i, path in enumerate(archive, 1):
            y = source(path)["output"]
            require(f"input.{i}", y, out[:, i - 1 : i])
            result = (
                rt.chips(
                    cascade(
                        rt, rt.rep(y), rt.rep(target[:, i - 1 : i].contiguous()), width
                    )
                )
                .flatten()
                .clone()
            )
            require(f"live_loss.{i}", result, loss[i - 1 : i])
            saved.append(result)
        save(
            folder / "loss.safetensors",
            {"device": actual, "live": torch.cat(saved), "gold": loss},
        )
        print("DONE LOSS")
    finally:
        rt.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("previous", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("archive", nargs="*", type=Path)
    args = cli.parse_args()
    main(args.folder, args.archive)
