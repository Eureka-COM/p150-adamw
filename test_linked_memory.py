import contextlib
import io
import unittest
from types import SimpleNamespace

import torch

from linked_memory import WIDTH, combine, validate

# isort: split
from reverse_read import Reverse


class Cache(unittest.TestCase):
    def setUp(self):
        self.rt = SimpleNamespace(ttnn=SimpleNamespace(tt=torch), chips=lambda x: x)
        self.branches = {
            s: {k: torch.full((1, 4, 64, n), v) for k, n in WIDTH.items()}
            for s, v in (("short", 0.0), ("long", 1.0))
        }
        self.tape = {
            k: torch.cat([branch[k] for branch in self.branches.values()], dim=1)
            for k in WIDTH
        }

    def test_same_device_object(self):
        resident = combine(self.rt, self.branches)
        op = Reverse(self.rt, {}, resident=resident)
        with contextlib.redirect_stdout(io.StringIO()):
            produced = validate(self.rt, resident, self.tape, "produce")
            consumed = validate(self.rt, resident, self.tape, "consume")
        self.assertEqual(sum(v.numel() for v in produced.values()), 115200)
        for k in WIDTH:
            self.assertIs(op.put(k), resident[k])
            self.assertNotEqual(produced[k].data_ptr(), resident[k].data_ptr())
            self.assertTrue(torch.equal(produced[k], consumed[k]))

    def test_missing_reordered_and_nonfinite(self):
        with self.assertRaises(ValueError):
            combine(self.rt, dict(reversed(list(self.branches.items()))))
        self.branches["short"].pop("p")
        with self.assertRaises(ValueError):
            combine(self.rt, self.branches)
        with contextlib.redirect_stdout(io.StringIO()):
            for k in WIDTH:
                for value in (-0.0, float("inf"), float("nan")):
                    changed = self.tape[k].clone()
                    changed.flatten()[0] = value
                    with self.assertRaises(ValueError):
                        validate(
                            self.rt, {**self.tape, k: changed}, self.tape, "consume"
                        )
                with self.assertRaises(ValueError):
                    validate(
                        self.rt,
                        {**self.tape, k: self.tape[k].flip(1)},
                        self.tape,
                        "consume",
                    )
                with self.assertRaises(ValueError):
                    validate(
                        self.rt,
                        {n: v for n, v in self.tape.items() if n != k},
                        self.tape,
                        "consume",
                    )
