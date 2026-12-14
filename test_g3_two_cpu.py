import unittest

import torch
from torch.nn import functional as F

from g3_gradient import load_gradient, stack_study
from g3_two_cpu import cases


class TwoStepsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(cases())

    def test_snapshots(self):
        first, second = self.rows
        self.assertEqual((first[0], second[0]), (1, 2))
        w0, g0, spans = load_gradient()
        self.assertTrue(torch.equal(first[1], w0))
        self.assertTrue(torch.equal(first[4], g0))
        for t in first[2:4]:
            self.assertEqual(t.count_nonzero().item(), 0)
        for _, w, m, v, g, layout, after in self.rows:
            self.assertEqual(layout, spans)
            self.assertEqual(set(after), {"w", "m", "v"})
            for t in (w, m, v, g, *after.values()):
                self.assertEqual(t.shape, (200704,))
                self.assertEqual(t.dtype, torch.float32)
                self.assertEqual(t.device.type, "cpu")
                self.assertFalse(t.requires_grad)
                self.assertTrue(torch.isfinite(t).all())
                self.assertEqual(t[199976:].count_nonzero().item(), 0)
        for key, t in zip(("w", "m", "v"), second[1:4], strict=True):
            self.assertTrue(torch.equal(first[-1][key], t))

    def test_second_gradient(self):
        first, second = self.rows
        layers, ctx, x = stack_study.build(None)
        inputs, target = stack_study.batch(x, 2)
        layer = layers[0]
        params = dict(layer.named_parameters())

        def gradient():
            pred = layer(inputs.detach().requires_grad_(), ctx)
            grads = torch.autograd.grad(
                F.mse_loss(pred, target), tuple(params.values())
            )
            return torch.cat([t.flatten() for t in grads])

        actual = second[4][:199976]
        self.assertFalse(torch.equal(gradient(), actual))
        with torch.no_grad():
            for name, i, j in first[5]:
                params[name].copy_(first[-1]["w"][i:j].view_as(params[name]))
        self.assertTrue(torch.equal(gradient(), actual))

    def test_scalar_order(self):
        for step, w, m, v, g, spans, after in self.rows:
            # Compute scalar differences in Python before tensor operations round them.
            a, b = 0.9, 0.99
            mt = m + (g - m) * (1 - a)
            vt = v * b + (g * (1 - b)) * g
            n = spans[-1][2]

            def compare(
                label, mt, vt, spans=spans, b=b, step=step, n=n, a=a, w=w, after=after
            ):
                roots = torch.cat([vt[i:j].sqrt() for _, i, j in spans])
                denom = roots / (1 - b**step) ** 0.5 + 1e-6
                delta = (mt[:n] * (-5e-4 / (1 - a**step))) / denom
                wt = w[:n] * (1 - 5e-4 * 0.01) + delta
                for key, t in (("m", mt), ("v", vt), ("w", wt)):
                    same = t[:n].view(torch.int32) == after[key][:n].view(torch.int32)
                    hits = int(same.sum())
                    print("STEP", step, label, key, hits, "/", n, flush=True)
                    if label == "single_round" or step == 1:
                        self.assertEqual(hits, n, (step, label, key))

            compare("separate", mt, vt)
            # Probe a single FP32 rounding of each multiply-add via FP64.
            c = torch.tensor(1 - a, dtype=torch.float32)
            mt = (m.double() + (g - m).double() * c).float()
            vt = ((v * b).double() + (g * (1 - b)).double() * g).float()
            compare("single_round", mt, vt)


if __name__ == "__main__":
    unittest.main()
