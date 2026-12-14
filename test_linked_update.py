import unittest
from types import SimpleNamespace

import torch

from live_update import update_tensors


class SharedUpdate(unittest.TestCase):
    def test_shapes(self):
        gen = torch.Generator().manual_seed(45)
        fields = [torch.randn((1, 2, 128, 128), generator=gen) for _ in range(4)]
        fields[2].abs_().add_(1.0e-5)
        tt = SimpleNamespace(
            **{
                key: getattr(torch, key)
                for key in ("gt", "eq", "abs", "sign", "where", "reciprocal")
            }
        )

        def apply(values):
            return update_tensors(
                tt, 3, *values, lambda x: torch.full_like(values[0], x), torch.sqrt
            )

        # Same formula on each 32-row shard must reproduce the full tensor.
        full = apply(fields)
        pieces = [
            apply(part)
            for part in zip(*(x.chunk(4, dim=2) for x in fields), strict=True)
        ]
        for i, val in enumerate(full):
            self.assertTrue(
                torch.equal(
                    val.view(torch.int32),
                    torch.cat([p[i] for p in pieces], dim=2).view(torch.int32),
                )
            )

    def test_update_uses_roots(self):
        x = torch.ones(8)
        calls = []

        def root(v):
            calls.append(v)
            return torch.sqrt(v)

        w, m, v = update_tensors(
            torch, 3, x, x, x, x, lambda v: torch.full_like(x, v), root
        )
        self.assertIs(calls[0], v)
        self.assertEqual(len(calls), 1)
        self.assertTrue(torch.equal(m, x))
        self.assertTrue((w < x).all())
