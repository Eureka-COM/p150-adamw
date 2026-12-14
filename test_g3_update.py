import unittest
from contextlib import redirect_stdout
from io import StringIO

import torch

from g3_update import PADDED, N, compare, run


class UpdateTest(unittest.TestCase):
    def test_all_words(self):
        a = torch.zeros(PADDED)
        b = a.clone()
        b[N:] = 1
        with redirect_stdout(StringIO()):
            self.assertTrue(
                compare("tt_vs_softfloat", {"v": b}, {"v": a}, [("v", 0, N)])
            )
            for bad in (-a, a.half(), a[:-1], a.reshape(1, -1), a * float("nan")):
                with self.assertRaises(ValueError):
                    compare("tt_vs_softfloat", {"v": bad}, {"v": a}, [("v", 0, N)])
            with self.assertRaises(ValueError):
                compare("host_sqrt_vs_torch", {}, {"v": a}, [])

    def test_reject_changed_evidence(self):
        from pathlib import Path

        with self.assertRaisesRegex(ValueError, "wrong G3"):
            run(Path(__file__))
