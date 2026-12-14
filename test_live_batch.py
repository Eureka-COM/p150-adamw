import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from g3_two_cpu import cases
from live_batch import digest, factory_for, read_state
from live_update import KEYS, reference
from step_from_tt import _flatten, stack_study


class LiveBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first, cls.second = list(cases(2, with_loss=True))
        cls.prev = cls.first[6]

    def test_changed_batch(self):
        make = factory_for(self.prev["w"])
        layers, ctx, x = make(None)
        data, target = stack_study.batch(x, 2)
        y = layers[0](data.requires_grad_(), ctx)
        loss = torch.nn.functional.mse_loss(y, target)
        loss.backward()
        w, g, spans = _flatten(layers[0])
        prev, grad, layout, out, dx, value, after = reference(2)
        self.assertEqual(spans, layout)
        self.assertEqual(
            digest(w, g, loss), digest(self.second[1], self.second[4], self.second[-1])
        )
        self.assertEqual(digest(g, y, data.grad, loss), digest(grad, out, dx, value))
        for k, prior in zip(KEYS, prev, strict=True):
            self.assertEqual(digest(prior), digest(self.prev[k]))
            self.assertEqual(digest(after[k]), digest(self.second[6][k]))
        initial = stack_study.build(None)[0][0]
        stale = initial(data.detach(), ctx)
        self.assertNotEqual(digest(stale), digest(out))
        self.assertNotEqual(digest(g), digest(self.first[4]))
        self.assertNotEqual(digest(w), digest(self.first[1]))

    def test_corrupt(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "state.safetensors"
            state = {k: self.prev[k].clone() for k in KEYS}
            save_file(state, file)
            fp = digest(*(state[k] for k in KEYS))
            read_state(file, fp)
            for k in KEYS:
                for idx in (0, 199975, 199976):
                    broken = state[k].clone()
                    broken.view(torch.int32)[idx] ^= 1
                    save_file({**state, k: broken}, file)
                    with self.assertRaises(ValueError):
                        read_state(file, fp)
            for v in (state["w"].double(), state["w"][:-1], state["w"] * float("nan")):
                with self.assertRaises(ValueError):
                    factory_for(v)
