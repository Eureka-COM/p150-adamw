"""Probe adjacent positive FP32 words, independent of the two model batches."""

import torch


def run():
    for base in (0x3F800000, 0x40000000, 0x31450000, 0x33410000):
        x = torch.arange(base, base + 65536, dtype=torch.int32).view(torch.float32)
        ref = x.double().sqrt().float()
        observed = x.sqrt()
        delta = observed.view(torch.int32) - ref.view(torch.int32)
        lower = (observed[1:] < observed[:-1]).nonzero().flatten()
        print(
            "NEIGHBOURS",
            hex(base),
            int((delta == 0).sum()),
            x.numel(),
            int(delta.min()),
            int(delta.max()),
            lower.numel(),
        )
        if lower.numel():
            i = int(lower[0])
            print(
                "DECREASE",
                *(
                    hex(int(v.view(torch.int32)[k]))
                    for v in (x, observed, ref)
                    for k in (i, i + 1)
                ),
            )
        for name, candidate in (
            ("x_rsqrt", x * x.rsqrt()),
            ("div", 1 / x.rsqrt()),
            ("div_round", x / ref),
            ("x_inv", x * (1 / ref)),
            ("x_invd", x * x.double().rsqrt().float()),
        ):
            print("CANDIDATE", name, int((candidate == observed).sum()), x.numel())
    print("DONE NEIGHBOURS")


if __name__ == "__main__":
    run()
