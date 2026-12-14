import unittest
from contextlib import redirect_stdout
from io import StringIO

import torch

from hybrid_step import backward, stack_study


class RecomputeTest(unittest.TestCase):
    def test_observed(self):
        net, ctx, x = stack_study.build(None)
        with torch.no_grad():
            y = net[0](x, ctx)
        with redirect_stdout(StringIO()):
            _, _, spans, gold = backward(y)
            self.assertEqual(len(spans), 21)
            self.assertEqual(list(gold), ["w", "m", "v"])
            altered = y.clone()
            altered[0, 1, 2] += 1
            with self.assertRaisesRegex(ValueError, "forward"):
                backward(altered)
