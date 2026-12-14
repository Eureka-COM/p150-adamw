"""CPU reference weights and one real MSE gradient for the first MosaicBlock."""

import sys
from pathlib import Path

import torch
from torch.nn import functional as F

# stack_study and its sibling imports are standalone scripts.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p150-pytorch"))
try:
    import stack_study
    from stack_bitwise import words  # noqa: F401 - re-export for the update script
finally:
    sys.path.pop(0)


def _flatten(layer):
    weights, gradients, spans = [], [], []
    start = 0
    for name, parameter in layer.named_parameters():
        if parameter.grad is None:
            raise ValueError(f"missing gradient for {name}")
        for kind, tensor, parts in (
            ("weight", parameter, weights),
            ("gradient", parameter.grad, gradients),
        ):
            if tensor.dtype != torch.float32 or tensor.device.type != "cpu":
                raise ValueError("expected CPU FP32 " + kind)
            flat = tensor.detach().flatten()
            if not torch.isfinite(flat).all():
                raise ValueError(f"non-finite {kind} for {name}")
            parts.append(flat)
        end = start + parameter.numel()
        spans.append((name, start, end))
        start = end

    if (len(spans), start) != (21, 199976):
        raise ValueError(f"unexpected layout: {len(spans)} parameters, {start} values")
    padding = (0, -start % 1024)
    return (
        F.pad(torch.cat(weights), padding),
        F.pad(torch.cat(gradients), padding),
        spans,
    )


def load_gradient() -> tuple[torch.Tensor, torch.Tensor, list[tuple[str, int, int]]]:
    """Return flat CPU FP32 weights, gradients and unpadded half-open spans."""
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        layers, ctx, x = stack_study.build(None)
        _, target = stack_study.batch(x, 1)
        layer = layers[0]
        prediction = layer(x.detach().requires_grad_(), ctx)
        F.mse_loss(prediction, target).backward()
        return _flatten(layer)
