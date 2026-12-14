"""Screen future pinned batches with a CPU reproduction of the TT dot order only."""

import torch

from g3_two_cpu import cases
from live_batch import factory_for
from live_update import match
from step_from_tt import words

# isort: split
from ffn_cases import capture
from projection_bits import compensated_mac, refined_mac


def product(a, b, *, split=False, refine=False):
    m, k = a.shape
    if k != b.shape[0] or (split and k != 256):
        raise ValueError("dimensions")
    z = torch.zeros(m, b.shape[1])
    for i in range(k):
        if split and i == 128:
            left = z
            z = torch.zeros_like(z)
        u, v = a[:, i : i + 1], b[i : i + 1, :]
        z = refined_mac(torch, u, v, z) if refine else compensated_mac(u, v, z)
    return left + z if split else z


def operands(t):
    def flat(name):
        return t[name].squeeze(0)

    return {
        "down": (flat("act"), t["w2"].T, flat("delta"), True),
        "dact": (flat("dy"), t["w2"], flat("dact"), False),
        "dw2": (flat("dy").T, flat("act"), t["dw2"], False),
        "dw1": (flat("dgate").T, flat("z"), t["dw1"], False),
        "dw3": (flat("dup").T, flat("z"), t["dw3"], False),
        "left": (flat("dgate"), t["w1"], flat("dgate") @ t["w1"], True),
        "right": (flat("dup"), t["w3"], flat("dup") @ t["w3"], True),
    }


def run(*, all_refined=False):
    failed = 0
    print("METHOD", "refined" if all_refined else "original", flush=True)
    for n, w, _, _, g, _, after, loss in cases(100, with_loss=True):
        match(n, loss, g, after)
        t = capture(n, factory=factory_for(w))
        for key, (a, b, ref, split) in operands(t).items():
            x = product(a, b, split=split, refine=all_refined)
            eq, first = words(x, ref)
            print("SCREEN", n, key, int(eq.sum()), eq.numel(), first, flush=True)
            failed += int((~eq).sum())
            if not eq.all() and not all_refined:
                alt = product(a, b, split=split, refine=True)
                bits, err = words(alt, ref)
                print(
                    "ALTERNATIVE",
                    n,
                    key,
                    int(bits.sum()),
                    bits.numel(),
                    err,
                    flush=True,
                )
    if all_refined and failed:
        raise ValueError(f"{failed} mismatches")
    print("DONE CPU SCREEN", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--refined", action="store_true")
    run(all_refined=parser.parse_args().refined)
