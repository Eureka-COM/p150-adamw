import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from audit_weights import live_events, operands, verify_weights
from device_states import DeviceStates
from probe_weights import expected, stress
from weight_views import SHAPES, verify


class TestDeviceWeights(unittest.TestCase):
    def test_operands(self):
        w = stress()
        out = operands(w)
        lookup = expected(w)
        self.assertEqual(set(out), set(SHAPES))
        self.assertEqual(set(out), set(lookup))
        for name, t in lookup.items():
            self.assertEqual(tuple(t.shape), (1, *SHAPES[name]))
            verify(out[name], t.flatten())

    def test_stale(self):
        w = stress()
        rows = live_events(54, "carry", w)
        verify_weights(rows, 54, 53, w)
        for bad in (
            rows[1:],
            rows[::-1],
            rows + rows[-1:],
            [" " + rows[0]] + rows[1:],
            rows[:1] + [rows[1].replace("carry", "seed")] + rows[2:],
            rows[:6] + rows[6:8][::-1] + rows[8:],
        ):
            with self.assertRaises(ValueError):
                verify_weights(bad, 54, 53, w)
        for i in (0, 199975, 199976):
            other = w.clone()
            other.view(torch.int32)[i] ^= -2147483648
            with self.assertRaises(ValueError):
                verify_weights(rows, 54, 53, other)
            with self.assertRaises(ValueError):
                verify(w, other)

    def test_reuse(self):
        rt = Mock()
        carry = DeviceStates(rt, 53)
        source = stress()
        mode, value = carry.for_forward(rt, 53, source)
        self.assertEqual(mode, "seed")
        rt.rep.assert_called_once()
        self.assertEqual(rt.rep.call_args.args[0].data_ptr(), source.data_ptr())
        with self.assertRaises(ValueError):
            carry.for_forward(rt, 53, source)
        calls = []
        mode, items = carry.acquire(rt, 53, [source, 1, 2], calls.append)
        self.assertEqual((mode, calls), ("upload", [1, 2]))
        self.assertIs(value, items[0])
        updated = tuple(SimpleNamespace(shape=(1, 1, 448, 448)) for _ in range(3))
        carry.store(rt, 53, updated)
        for ref, step in ((rt, 53), (rt, 55), (object(), 54)):
            with self.assertRaises(ValueError):
                carry.for_forward(ref, step, None)
        mode, value = carry.for_forward(rt, 54, None)
        self.assertEqual(mode, "carry")
        self.assertIs(value, updated[0])
        mode, items = carry.acquire(rt, 54, None, None)
        self.assertEqual(mode, "carry")
        self.assertIs(items[0], value)
        rt.rep.assert_called_once()
        carry.store(rt, 54, updated)
        carry.for_forward(rt, 55, None)
        carry.buffers = updated[::-1]
        with self.assertRaises(ValueError):
            carry.acquire(rt, 55, None, None)

    def test_replay_sequence(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from audit_weight_chain import audit

        sample = [
            "TARGET 1chip [0]",
            "INITIAL hash",
            "WEIGHTS START 1 seed hash",
            "NEXT NORM 1 hash",
            "REPLAY STATE 1 hash",
            "WEIGHTS START 2 carry hash",
            "NEXT NORM 2 hash",
            "REPLAY STATE 2 hash",
        ]
        with (
            TemporaryDirectory() as d,
            patch("audit_weight_chain.expected", return_value=sample),
        ):
            data = Path(d) / "raw.log"
            snap = Path(d) / "snap"

            def write(rows):
                snap.write_text("\n".join(rows) + "\n")
                data.write_bytes(snap.read_bytes() + b"step3\n")

            write(sample)
            audit(Path(d), data, snap)
            with self.assertRaises(ValueError):
                audit(Path(d), data)
            data.write_bytes(b"unknown\n")
            with self.assertRaises(ValueError):
                audit(Path(d), data, snap)
            for i, row in enumerate(sample):
                for replacement in (
                    [],
                    [row, row],
                    [" " + row],
                    [row.replace("hash", "wrong") + "!"],
                ):
                    write(sample[:i] + replacement + sample[i + 1 :])
                    with self.assertRaises(ValueError):
                        audit(Path(d), data, snap)

    def test_final_environment_and_combined(self):
        import contextlib
        import io
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from audit_weight_chain import ENVIRONMENT, audit, combined_sequence

        steps = ["TARGET 1chip [0]", "INITIAL hash"]
        for n in range(1, 101):
            steps.extend(
                [
                    f"WEIGHTS START {n} carry hash",
                    "EXACT next_norm 8192 8192 -",
                    f"FIXTURE {n} hash",
                    "EXACT profile.sqrt 200704 200704 -",
                    f"REPLAY STATE {n} hash",
                ]
            )
        fused = combined_sequence(steps, 100)
        self.assertEqual(len(fused) - len(steps), 300)
        with (
            TemporaryDirectory() as d,
            patch("audit_weight_chain.expected", return_value=steps),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            log = Path(d) / "raw"
            for combined, events in ((False, steps), (True, fused)):

                def verify(lines, flag):
                    log.write_text("\n".join(lines) + "\n")
                    audit(Path(d), log, combined=flag)

                good = [ENVIRONMENT, *events, "PASS VIEW REPLAY 100", "EXIT 0"]
                verify(good, combined)
                with self.assertRaises(ValueError):
                    verify(good, not combined)
                for bad in (
                    [ENVIRONMENT, *good],
                    ["PASS fabricated", *good],
                    [ENVIRONMENT + " ", *good[1:]],
                    [*good[1:-1], ENVIRONMENT, good[-1]],
                    [*good[:-1], "EXIT 0", "EXIT 0"],
                    [" SCALARS 1 fake", *good],
                    ["PASS VIEW REPLAY 100", *good],
                    good[:-1] + ["EXIT 1"],
                ):
                    with self.assertRaises(ValueError):
                        verify(bad, combined)
                if combined:
                    for token in ("FILL ", "FILLED ", "SCALARS "):
                        j = next(i for i, r in enumerate(good) if r.startswith(token))
                        with self.assertRaises(ValueError):
                            verify(good[:j] + good[j + 1 :], True)
