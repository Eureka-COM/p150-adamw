import unittest
from unittest.mock import patch

import torch

from step_from_tt import combine, require, stack_study


class TestTTGradients(unittest.TestCase):
    def setUp(self):
        self.layer = stack_study.build(None)[0][0]
        self.a = {
            "skip": torch.zeros(1, 1, 64, 128),
            "output": torch.zeros(1, 1, 64, 128),
            "dcore": torch.zeros(1, 2, 64, 128),
        }
        self.b = {"dh": torch.zeros(1, 1, 64, 128)}
        self.values = {}
        for i, (key, p) in enumerate(self.layer.named_parameters(), 1):
            if key == "attention_norm.weight":
                continue
            value = torch.full_like(p, float(i))
            self.values[key] = value
            if key.startswith("feed_forward."):
                self.a[key] = value[None, None]
            elif key == "ffn_norm.weight":
                self.a[key] = value.view(1, 1, 1, 128)
            elif key.endswith("proj_out.weight"):
                self.a[key] = value[None]
            elif key.endswith("value_scale"):
                self.a[key] = value
            elif p.ndim == 2:
                self.b[key] = value[None, None]
            else:
                self.b[key] = value.view(1, 4, 1, 1)

    def test_partition_and_rejection(self):
        with patch("step_from_tt.verify", return_value="test"):
            result = combine(self.layer, self.a, self.b, 1)
            self.assertEqual(len(result), 20)
            for k, v in result.items():
                self.assertTrue(torch.equal(v, self.values[k]))
            for source in (self.a, self.b):
                for key in list(source):
                    old = source.pop(key)
                    with self.assertRaises(ValueError):
                        combine(self.layer, self.a, self.b, 1)
                    source[key] = old
            for v in (
                self.b["dh"].flatten(),
                self.b["dh"].double(),
                self.b["dh"] * float("inf"),
            ):
                with self.assertRaises(ValueError):
                    combine(self.layer, self.a, dict(self.b, dh=v), 1)
            with self.assertRaises(ValueError):
                combine(self.layer, self.a, dict(self.b, extra=self.b["dh"]), 1)

    def test_dcore_and_signed_zero(self):
        with self.assertRaisesRegex(ValueError, "unexpected dcore"):
            combine(self.layer, self.a, self.b, 1)
        with self.assertRaises(ValueError):
            require("signed", torch.tensor([0.0]), torch.tensor([-0.0]))


class TestControls(unittest.TestCase):
    def test_only_sqrt_is_replaced(self):
        from root_effect import RoundedSqrt

        x = torch.tensor([0.125, 2.0, 3.25, 999.1])
        with RoundedSqrt() as mode:
            y = torch.sqrt(x)
            z = (x + 1.0) / 3.0
        self.assertEqual(mode.sizes, [4])
        self.assertTrue(
            torch.equal(
                y.view(torch.int32), x.double().sqrt().float().view(torch.int32)
            )
        )
        self.assertTrue(torch.equal(z, (x + 1.0) / 3.0))
        with self.assertRaises(ValueError), RoundedSqrt():
            torch.sqrt(x.double())

    def test_transcript_tampering(self):
        from audit_series19 import HERE, counts, select

        rows = (HERE / "step19.log").read_text().splitlines()
        for case in (1, 2):
            end = rows.index(f"DONE STEP {case}") + 1
            lines, rows = rows[:end], rows[end:]
            sizes = {
                v[1]: int(v[3])
                for v in (r.split() for r in select(lines, "EXACT ")[4:-2])
            }
            counts(lines, sizes)
            for prefix in (
                "EXACT dx ",
                "EXACT attention_norm.",
                "PARAM from_tt v ",
                "FIELD from_tt w ",
            ):
                idx = lines.index(select(lines, prefix)[0])
                for changed in ([], [lines[idx]] * 2, [lines[idx] + " 0"]):
                    with self.assertRaises(ValueError):
                        counts(lines[:idx] + changed + lines[idx + 1 :], sizes)
