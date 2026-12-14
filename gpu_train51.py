"""One G3 block on CUDA using the proposed TT reduction and optimizer equations."""

import hashlib
import os
import sys
import time
from pathlib import Path

import torch
from edge_refine import refined_mac
from fp32_refine import quotient, root
from g3_capture import SOURCE, model, packed, sha
from gpu_norm50 import device_rsq, pace, take
from gpu_rsq49 import pinned
from norm48 import INPUT, guard, require
from norm50 import backward, forward

from order46 import N, order


def advance(n, state, grad):
    # Track the agreement of the compensation formulae with ordinary CUDA
    # operations on their own operands. Neither diagnostic feeds the update.
    checks = []

    def record(a, b):
        checks.append((a.view(torch.int32) != b.view(torch.int32)).sum())
        return a

    def mac(a, b, c):
        return record(refined_mac(torch, a, b, c), torch.addcmul(c, a, b))

    def sqrt(x):
        zero = x == 0
        safe = torch.where(zero, 1.0, x)
        return record(torch.where(zero, x, root(torch, safe)), x.sqrt())

    def div(a, b):
        return record(quotient(torch, a, b), a / b)

    result = order(n, state, grad, lambda k: torch.full_like(grad, k), mac, sqrt, div)
    require(len(checks) == 5, "expected m v root division w")
    print("ARITH", n, *torch.stack(checks).tolist())
    if n in (1, 2, 50, 100):
        alt = order(
            n,
            state,
            grad,
            lambda k: torch.full_like(grad, k),
            lambda a, b, c: a * b + c,
            sqrt,
            div,
        )
        print(
            "SPLIT",
            n,
            *(
                int((x.view(torch.int32) != y.view(torch.int32)).sum())
                for x, y in zip(result, alt, strict=True)
            ),
        )
    return result


def install(params, weights):
    sizes = [p.numel() for p in params]
    with torch.no_grad():
        for p, x in zip(params, weights.split(sizes), strict=True):
            p.copy_(x.view_as(p))
    require(
        torch.equal(packed(params).view(torch.int32), weights.view(torch.int32)),
        "weight handoff",
    )


def run(src, dest):
    from bh_mosaic.models import mosaic_block_tt as mm

    require(sha(Path(mm.__file__)) == SOURCE and not dest.exists(), "source/output")
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "GPU config",
    )
    data = pinned(src, INPUT)
    guard()
    torch.cuda.set_per_process_memory_fraction(0.10, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    print(
        "RUNTIME", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)
    )
    print("INPUT", INPUT, SOURCE)
    rsq = device_rsq()
    torch.manual_seed(151)
    block, ctx = model(mm, data)
    params = list(block.parameters())
    require(
        block.layout == "flat"
        and len(params) == 21
        and block.ffn_norm.eps == block.attention_norm.eps == 1e-5,
        "G3",
    )
    w = packed(params)
    state = w, torch.zeros_like(w), torch.zeros_like(w)
    calls = []

    class Residual(torch.autograd.Function):
        @staticmethod
        def forward(context, x, w, name):
            y, saved = forward(x, w, take, rsq)
            context.save_for_backward(*saved)
            context.label = name
            calls.append("f." + name)
            return x.clone(), y

        @staticmethod
        def backward(context, skip, dy):
            dx, dw = backward(context.saved_tensors, dy, skip, take)
            calls.append("b." + context.label)
            return dx, dw.flatten(), None

    with dest.open("xb") as stream:
        for n in range(1, 101):
            if n % 10 == 1:
                guard()
            t = time.monotonic()
            calls.clear()
            block.zero_grad(set_to_none=True)
            x = data["x"].roll(n - 1, 1).cuda().requires_grad_()
            target = data["targets"][n - 1].cuda()
            skip, h = Residual.apply(x, block.attention_norm.weight, "attention")
            mid = skip + block._memories(
                [block.short_memory, block.long_memory, block.cluster_memory], h, ctx
            )
            residual, f = Residual.apply(mid, block.ffn_norm.weight, "ffn")
            out = residual + block._ffn(f)
            loss = torch.nn.functional.mse_loss(out, target)
            loss.backward()
            require(calls == ["f.attention", "f.ffn", "b.ffn", "b.attention"], "graph")
            g = packed(p.grad for p in params)
            state = advance(n, state, g)
            install(params, state[0])
            fields = (out, loss, x.grad, g, *state)
            require(
                all(a.is_cuda and a.dtype == torch.float32 for a in fields), "types"
            )
            flat = torch.cat([a.detach().flatten() for a in fields])
            require(
                flat.numel() == 16385 + N * 4 and bool(torch.isfinite(flat).all()),
                "invalid result",
            )
            raw = flat.cpu().numpy().tobytes()
            stream.write(raw)
            stream.flush()
            print("STEP", n, *calls, hashlib.sha256(raw).hexdigest())
            pace(t)
    guard()
    print("PEAK_BYTES", torch.cuda.max_memory_allocated())
    print("DONE", sha(dest))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path("trajectory.bin"))
