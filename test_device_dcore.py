"""Exercise both boundaries without a TT runtime and mutate the evidence."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import live_batch
import live_reverse
from audit_grid_chain import check_predecessor, sections, verify_dcore
from live_batch import CoreGradient


class TestDeviceCore(unittest.TestCase):
    def test_guard(self):
        rt = object()
        x = SimpleNamespace(shape=(1, 2, 64, 128))
        cache = CoreGradient(rt, 5)
        with self.assertRaises(ValueError):
            cache.take(rt, 5)
        for a, b, c in [
            (rt, 6, x),
            (object(), 5, x),
            (rt, 5, torch.zeros(x.shape)),
            (rt, 5, SimpleNamespace(shape=(1, 8, 64, 32))),
        ]:
            with self.assertRaises(ValueError):
                cache.store(a, b, c)
        cache.store(rt, 5, x)
        with self.assertRaises(ValueError):
            cache.store(rt, 5, x)
        for a, b in [(rt, 6), (object(), 5)]:
            with self.assertRaises(ValueError):
                cache.take(a, b)
        self.assertIs(cache.take(rt, 5), x)
        with self.assertRaises(ValueError):
            cache.take(rt, 5)
        with self.assertRaises(ValueError):
            cache.store(rt, 5, x)

    def test_join_to_gate(self):
        rt = Mock()
        x = SimpleNamespace(shape=(1, 2, 64, 128))
        cpu = torch.zeros(x.shape)
        rt.chips.return_value = cpu
        cache = CoreGradient(rt, 4)

        def joined(*args, record, **kwargs):
            record.update(dict.fromkeys(range(10)))
            return x

        with (
            patch.object(live_batch, "joined", joined),
            patch.object(live_batch, "capture", return_value={"dcore": cpu.clone()}),
        ):
            cpu[0, 0, 0, 0] = -0.0
            with self.assertRaises(ValueError):
                live_batch.front(rt, 4, None, core_gradient=cache)
            self.assertIsNone(cache.tensor)
            cpu.zero_()
            record = live_batch.front(rt, 4, None, core_gradient=cache)
        op = Mock()
        op.put.side_effect = AssertionError("CPU upload")
        op.check.side_effect = lambda name, value: value
        op.gate.side_effect = StopIteration
        with (
            patch.object(live_reverse, "Projection", return_value=op),
            patch.object(live_reverse, "capture", return_value={"dcore": cpu.clone()}),
            self.assertRaises(StopIteration),
        ):
            live_reverse.backward(rt, 4, None, record, None, core_gradient=cache)
        self.assertIs(op.gate.call_args.args[0], x)
        op.put.assert_not_called()
        op.stop.assert_called_once()

    def test_markers(self):
        d = "a" * 64
        rows = [
            "HASH dcore " + d,
            "DONE JOINED 4",
            "DCORE STORE 4",
            "DCORE 4 " + d,
            "DCORE TAKE 4",
            "FF dcore 16384 16384 -",
            "DONE LIVE BACK 4",
        ]
        verify_dcore(rows, 4, True)
        with self.assertRaises(ValueError):
            verify_dcore(rows, 4, False)
        for i, row in enumerate(rows):
            for parts in ([], [row, row], [" " + row]):
                with self.assertRaises(ValueError):
                    verify_dcore(rows[:i] + parts + rows[i + 1 :], 4, True)
        with self.assertRaises(ValueError):
            verify_dcore(rows[:2] + [rows[4], rows[3], rows[2]] + rows[5:], 4, True)

    def test_restart(self):
        for args in [
            (1, "file", None),
            (0, None, None),
            (2, None, "abc"),
            (101, None, None),
        ]:
            with self.assertRaises(ValueError):
                check_predecessor(*args)
        rows = [
            "TARGET 1chip [0]",
            "MATCH 1",
            "BEGIN LINKED 2",
            "EXP GRID 128",
            "DOT scan.forward 32 32",
            "WINDOW FORWARD " + "a" * 64,
            "DOT scan.du 32 32",
            "DOT scan.da 32 32",
            "FF dlog 768 768 -",
            "WINDOW REVERSE",
            "MATCH 2",
            "DONE LINKED 2",
            "EXIT 0",
        ]
        self.assertEqual([n for n, part in sections(rows, 2, False, first=2)], [2])
        for r in (
            rows[0:1] + rows[2:],
            rows + ["DCORE STORE 2"],
            ["[tt-metal] signal EXIT 0"] + rows,
        ):
            with self.assertRaises(ValueError):
                list(sections(r, 2, False, first=2))


class TestLayer(unittest.TestCase):
    def test_order_and_identity(self):
        rt = Mock()
        rt.chips.side_effect = lambda t: t.cpu
        cache = live_batch.LayerTensors(rt, 7)
        shape = (1, 1, 64, 128)
        values = {
            k: SimpleNamespace(shape=shape, cpu=torch.zeros(shape))
            for k in ["h", "output", "skip", "dh"]
        }
        with self.assertRaises(ValueError):
            cache.store(rt, 7, "h", torch.ones(shape))
        for ev in ("+h", "+output", "+skip", "-h", "+dh", "-dh", "-skip", "-output"):
            with self.assertRaises(ValueError):
                cache.finish()
            k = ev[1:]
            t = values[k]
            if ev.startswith("+"):
                with self.assertRaises(ValueError):
                    cache.store(rt, 8, k, t)
                cache.store(rt, 7, k, t)
            else:
                for val in [-0.0, 1.0, float("inf")]:
                    with self.assertRaises(ValueError):
                        cache.take(rt, 7, k, torch.full(shape, val))
                self.assertIs(cache.take(rt, 7, k, t.cpu.clone()), t)
                with self.assertRaises(ValueError):
                    cache.take(rt, 7, k, t.cpu)
        cache.finish()

    def test_audit(self):
        from pathlib import Path

        from audit_grid_chain import verify_layer

        values = {
            k: torch.full((1, 1, 64, 128), float(i))
            for i, k in enumerate(["h", "output", "skip", "dh"])
        }

        def take(k):
            return f"LAYER TAKE 4 {k} " + live_batch.digest(values[k])

        rows = [
            "EXACT normalization 8192 8192 -",
            "LAYER STORE 4 h",
            "LAYER NORMALIZED 4 " + live_batch.digest(values["h"]),
            "FF dresidual 8192 8192 -",
            "LAYER STORE 4 output",
            "LAYER STORE 4 skip",
            "DONE FFN 4",
            "DCORE TAKE 4",
            take("h"),
            "FF dh 8192 8192 -",
            "LAYER STORE 4 dh",
            "DONE LIVE BACK 4",
            take("dh"),
            take("skip"),
            take("output"),
            "DEVICE LOSS 4",
        ]
        with patch("audit_grid_chain.load_file", return_value=values):
            verify_layer(rows, 4, Path("."), True)
            for i, r in enumerate(rows):
                for parts in ([], [r, r], [r + "!"]):
                    with self.assertRaises(ValueError):
                        verify_layer(
                            rows[:i] + parts + rows[i + 1 :], 4, Path("."), True
                        )
            values["dh"][0, 0, 0, 0] = -0.0
            with self.assertRaises(ValueError):
                verify_layer(rows, 4, Path("."), True)
