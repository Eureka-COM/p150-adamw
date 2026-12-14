"""Compare TT sqrt candidates and measure sensitivity to CPU vector length."""

import torch

from step_from_tt import (
    PADDED,
    N,
    bridge_root,
    finish_first,
    open_device,
    reference,
    root,
    words,
)


def probe(rt, n):
    tt = rt.ttnn.tt
    _, _, _, w, g, spans, states = reference(n)

    def put(x):
        return rt.rep(x.expand(PADDED).contiguous().reshape(1, 1, 448, 448))

    def get(x):
        return rt.chips(x).flatten()

    print("PROBE", n, flush=True)
    tw, tg = put(w), put(g)
    m, v = tg * 0.1, (tg * 0.01) * tg
    actual = get(v)
    if not words(actual, states["v"])[0].all():
        raise ValueError("input v")
    target = bridge_root(actual, spans)
    exact = actual.double().sqrt().float()

    def measure(label, a, b):
        eq, first = words(a[:N], b[:N])
        print("SQRT", label, int(eq.sum()), N, first, flush=True)

    measure("double_vs_cpu", exact, target)
    zero = tt.eq(v, 0.0)
    u = tt.where(zero, 1.0, v)
    direct = tt.sqrt(u)
    rs = tt.rsqrt(u)
    for key, candidate in (
        ("native", direct),
        ("corrected", root(tt, u)),
        ("reciprocal", u * rs),
        ("newton", u * (rs * tt.rsub((u * rs) * rs * 0.5, 1.5))),
        ("average", (direct + u * tt.reciprocal(direct)) * 0.5),
    ):
        value = tt.where(zero, v, candidate)
        observed = get(value)
        measure(key + ".cpu", observed, target)
        measure(key + ".double", observed, exact)
        _, weight = finish_first(tt, put, tw, m, value)
        measure(key + ".weight", get(weight), states["w"])
    # Probe identical v words with different tensor lengths on the pinned host.
    neq = (
        (target[:N].view(torch.int32) != exact[:N].view(torch.int32))
        .nonzero()
        .flatten()
    )
    if neq.numel():
        j = int(neq[0])
        for length in (1, 4, 8, 16, 32, 64, 128, 1024, 32768):
            a = actual[j].repeat(length)
            v = a.sqrt().view(torch.int32)
            print(
                "LENGTH",
                n,
                j,
                length,
                hex(int(a[0].view(torch.int32))),
                hex(int(v[0])),
                len(v.unique()),
            )
    print("DONE ROOT", n)


if __name__ == "__main__":
    rt = open_device()
    try:
        for n in (1, 2):
            probe(rt, n)
    finally:
        rt.close()
