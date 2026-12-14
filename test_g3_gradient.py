import unittest

import torch

from g3_gradient import _flatten, load_gradient, stack_study


class GradientTest(unittest.TestCase):
    def test_every_word(self):
        w, g, spans = load_gradient()
        layers, ctx, x = stack_study.build(None)
        _, target = stack_study.batch(x, 1)
        layer = layers[0]
        params = dict(layer.named_parameters())
        loss = (layer(x.requires_grad_(), ctx) - target).square().mean()
        grads = torch.autograd.grad(loss, tuple(params.values()))

        self.assertEqual(len(spans), 21)
        self.assertEqual([name for name, _, _ in spans], list(params))
        offset = 0
        for (name, start, end), grad in zip(spans, grads):
            with self.subTest(name=name):
                self.assertEqual(start, offset)
                self.assertEqual(end, start + params[name].numel())
                self.assertTrue(torch.equal(w[start:end], params[name].flatten()))
                torch.testing.assert_close(g[start:end], grad.flatten(), rtol=0, atol=0)
            offset = end
        self.assertEqual(offset, 199976)
        for tensor in (w, g):
            self.assertEqual(tensor.shape, (196 * 1024,))
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertEqual(tensor.device.type, "cpu")
            self.assertFalse(tensor.requires_grad)
            self.assertTrue(torch.isfinite(tensor).all())
            self.assertTrue(tensor[:offset].count_nonzero())
            self.assertEqual(tensor[offset:].count_nonzero().item(), 0)

    def test_reproducible(self):
        state = torch.get_rng_state()
        w, g, spans = load_gradient()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        with torch.no_grad():
            w2, g2, spans2 = load_gradient()
        self.assertEqual(spans, spans2)
        self.assertTrue(torch.equal(w, w2))
        self.assertTrue(torch.equal(g, g2))

    def test_invalid_inputs(self):
        layer = torch.nn.Linear(2, 1, bias=False)
        with self.assertRaisesRegex(ValueError, "missing gradient for weight"):
            _flatten(layer)
        layer.weight.grad = torch.zeros_like(layer.weight)
        with self.assertRaisesRegex(ValueError, "unexpected layout"):
            _flatten(layer)
        layer.weight.grad[0, -1] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite gradient for weight"):
            _flatten(layer)
        layer.weight.detach()[0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "non-finite weight for weight"):
            _flatten(layer)


if __name__ == "__main__":
    unittest.main()
