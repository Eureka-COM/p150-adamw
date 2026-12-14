import contextlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from audit_constants import marker
from audit_packed import WEIGHTS, audit
from device_constants import DeviceConstants, coefficients
from live_update import update_tensors


class ConstantTest(unittest.TestCase):
    def test_fp32(self):
        ref = torch.tensor([0.0, -0.0, -1.5, 1e-42, torch.finfo(torch.float32).max])
        for n in range(1, 101):
            c = DeviceConstants(ref, n)
            for x in coefficients(n):
                self.assertTrue(
                    torch.equal(
                        c(x).view(torch.int32),
                        torch.full_like(ref, x).view(torch.int32),
                    )
                )
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                c.finish()
            self.assertEqual(out.getvalue(), marker(n) + "\n")

    def test_order(self):
        for n in (0, 101):
            with self.assertRaises(ValueError):
                DeviceConstants(torch.zeros(1), n)
        c = DeviceConstants(torch.zeros(1), 54)
        a, b = coefficients(54)
        with self.assertRaises(ValueError):
            c(b)
        c(a)
        with self.assertRaises(ValueError):
            c.finish()
        with self.assertRaises(ValueError):
            c(a)
        c(b)
        with self.assertRaises(ValueError):
            c(b)

    def test_updates(self):
        generator = torch.Generator().manual_seed(42)
        batch = [torch.randn(128, generator=generator) for _ in range(4)]
        batch[2] = batch[2].square()
        for n in (1, 2, 53, 54, 99, 100):
            ref = update_tensors(
                torch, n, *batch, lambda x: torch.full_like(batch[0], x), torch.sqrt
            )
            op = DeviceConstants(batch[0], n)
            obs = update_tensors(torch, n, *batch, op, torch.sqrt)
            self.assertEqual(op.used, 2)
            for a, b in zip(ref, obs, strict=True):
                self.assertTrue(torch.equal(a.view(torch.int32), b.view(torch.int32)))

    def test_markers(self):
        part = ["FIXTURE 1 x", "EXACT profile.sqrt 200704 200704 -", "REPLAY STATE 1 y"]
        with (
            TemporaryDirectory() as d,
            patch("audit_packed.trace", return_value=[part]),
        ):
            path = Path(d) / "raw"
            base = ["TARGET 1chip [0]", "INITIAL " + WEIGHTS]
            rows = base + part[:1] + [marker(1)] + part[1:]

            def check(seq, enabled=True):
                path.write_text("\n".join(seq) + "\n")
                audit(Path(d), path, path, device_constants=enabled)

            check(rows)
            with self.assertRaises(ValueError):
                check(rows, False)
            for alt in ([], [marker(1)] * 2, [marker(2)], [" " + marker(1)]):
                with self.assertRaises(ValueError):
                    check(rows[:3] + alt + rows[4:])
            with self.assertRaises(ValueError):
                check(rows[:3] + [rows[4], rows[3], rows[5]])
