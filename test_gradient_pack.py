import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import live_update
from audit_grid_chain import verify_pack
from audit_live import digest, spans
from gradient_pack import SHAPES, Gradients, descriptors


def layout():
    return [(k, i, j) for k, (i, j) in spans().items()]


class TestGradientPack(unittest.TestCase):
    def test_mapping(self):
        # Independent torch model of physical TT faces. Fill every unused lane
        # with -1 so selecting any padded source fails the final comparison.
        sources = {}
        order = layout()
        for key, (a, b, h, w) in SHAPES.items():
            ids = torch.cat(
                [
                    torch.arange(i, j)
                    for name, i, j in order
                    if name.split("_memory.")[-1] == key
                ]
            )
            raw = torch.nn.functional.pad(
                ids.reshape(a * b, h, w), (0, (-w) % 32, 0, (-h) % 32), value=-1
            )
            sources[key] = (
                raw.reshape(a * b, raw.size(1) // 32, 2, 16, raw.size(2) // 32, 2, 16)
                .permute(0, 1, 4, 2, 5, 3, 6)
                .reshape(-1, 1024)
            )
        result = []
        for name, i, j, width, page in descriptors(order):
            x = torch.arange(j - i)
            y, x = x // width, x % width
            if width == 1:
                result.append(sources[name][page + y, 0])
            else:
                p = page + (y // 32) * (width // 32) + x // 32
                face = (y % 32 // 16 * 2 + x % 32 // 16) * 256
                result.append(sources[name][p, face + y % 16 * 16 + x % 16])
        self.assertTrue(torch.equal(torch.cat(result), torch.arange(199976)))
        for invalid in [order[::-1], order[1:], order + [order[0]]]:
            with self.assertRaises(ValueError):
                descriptors(invalid)

    def test_guard(self):
        rt = object()
        c = Gradients(rt, 1)
        key = "value_interp"
        for value in [torch.zeros(SHAPES[key]), SimpleNamespace(shape=(1, 4, 1, 1))]:
            with self.assertRaises(ValueError):
                c.add(key, value)
        with self.assertRaises(ValueError):
            c.pack(rt, 1, layout())
        for k, shape in SHAPES.items():
            v = SimpleNamespace(shape=shape)
            c.add(k, v)
            with self.assertRaises(ValueError):
                c.add(k, v)
        for runtime, step in [(object(), 1), (rt, 2)]:
            with self.assertRaises(ValueError):
                c.pack(runtime, step, layout())
        c.used = True
        with self.assertRaises(ValueError):
            c.pack(rt, 1, layout())

    def test_no_host_gradient(self):
        rt = Mock()
        rt.rep.side_effect = lambda x: x
        rt.chips.side_effect = lambda t: t
        grad = torch.zeros(200704)
        packed = grad.clone().reshape(1, 1, 448, 448)
        buffers = Mock()
        buffers.pack.return_value = packed
        with patch.object(
            live_update, "update_tensors", side_effect=StopIteration
        ) as op:
            with self.assertRaises(StopIteration):
                live_update.update(
                    rt,
                    1,
                    [grad.clone() for _ in range(3)],
                    grad,
                    layout(),
                    gradients=buffers,
                )
            self.assertIs(op.call_args.args[5], packed)
            self.assertEqual(rt.rep.call_count, 3)
            for i in (0, 199975, 199976, 200703):
                packed.zero_()
                packed.flatten()[i] = -0.0
                with self.assertRaises(ValueError):
                    live_update.update(
                        rt,
                        1,
                        [grad.clone() for _ in range(3)],
                        grad,
                        layout(),
                        gradients=buffers,
                    )
            op.assert_called_once()

    def test_audit(self):
        g = torch.zeros(200704)
        log = [
            "DEVICE LOSS 1",
            "EXACT installed 200704 200704 -",
            "EXACT packed.g 200704 200704 -",
            f"GRAD PACK 1 13 21 199976 200704 {digest(g)}",
            "DEVICE ROOT 1",
        ]
        with patch("audit_grid_chain.load_file", return_value={"g": g}):
            verify_pack(log, 1, Path("."), True)
            with self.assertRaises(ValueError):
                verify_pack(log, 1, Path("."), False)
            for bad in [log[:i] + log[i + 1 :] for i in range(5)] + [
                log + log,
                log[::-1],
                log + [" EXACT upload.g 200704 200704 -"],
            ]:
                with self.assertRaises(ValueError):
                    verify_pack(bad, 1, Path("."), True)
            for i in (0, 199976):
                g.zero_()
                g[i] = -0.0
                with self.assertRaises(ValueError):
                    verify_pack(log, 1, Path("."), True)
