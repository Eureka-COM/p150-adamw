import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from audit_packed import WEIGHTS, audit, inputs, verify_states
from device_states import DeviceStates
from live_update import update


class TestStates(unittest.TestCase):
    def test_reuse(self):
        state = tuple(SimpleNamespace(shape=(1, 1, 448, 448)) for _ in range(3))
        rt = object()
        store = DeviceStates(rt, 11)
        for other, n in [(object(), 11), (rt, 12)]:
            with self.assertRaises(ValueError):
                store.acquire(other, n, [], None)
        with self.assertRaises(ValueError):
            store.store(rt, 11, state)
        mode, actual = store.acquire(rt, 11, range(3), lambda i: state[i])
        self.assertEqual(mode, "upload")
        for bad in [state[:2], state[:1] * 3, tuple(torch.ones(1) for _ in range(3))]:
            with self.assertRaises(ValueError):
                store.store(rt, 11, bad)
        store.store(rt, 11, actual)
        with self.assertRaises(ValueError):
            store.store(rt, 11, state)
        mode, used = store.acquire(rt, 12, None, None)
        self.assertEqual(mode, "carry")
        for x, y in zip(used, state, strict=True):
            self.assertIs(x, y)
        with self.assertRaises(ValueError):
            store.acquire(rt, 12, None, None)

    def test_update_refuses_bad_carry(self):
        rt = Mock()
        rt.rep.side_effect = AssertionError("state uploaded")
        rt.chips.side_effect = lambda x: x
        baseline = [torch.zeros(200704) for _ in range(3)]
        for i in range(3):
            carry = Mock()
            wrong = [x.clone() for x in baseline]
            wrong[i][199975] = -0.0
            carry.acquire.return_value = "carry", wrong
            pack = Mock()
            with self.assertRaisesRegex(ValueError, "carry"):
                update(
                    rt,
                    2,
                    baseline,
                    baseline[0],
                    [],
                    device_root=Mock(),
                    gradients=pack,
                    carry=carry,
                )
            pack.pack.assert_not_called()

    def test_audit(self):
        log = inputs(2, 1, "prev") + [
            "EXACT packed.g 200704 200704 -",
            "EXACT profile.sqrt 200704 200704 -",
            "ADAM OUTPUT 2 now",
            "DEVICE ROOT 2",
        ]
        verify_states(log, 2, 1, "prev", "now", True)
        for bad in [
            log[::-1],
            log + log,
            log[1:],
            log + [" EXACT upload.w 200704 200704 -"],
            inputs(2, 2, "prev") + log[4:],
        ]:
            with self.assertRaises(ValueError):
                verify_states(bad, 2, 1, "prev", "now", True)
        for before, after, enabled in [
            ("other", "now", True),
            ("prev", "other", True),
            ("prev", "now", False),
        ]:
            with self.assertRaises(ValueError):
                verify_states(log, 2, 1, before, after, enabled)

    def test_replay_prefix(self):
        with (
            TemporaryDirectory() as tmp,
            patch(
                "audit_packed.trace", return_value=[["FIXTURE 1 a", "REPLAY STATE 1 b"]]
            ),
        ):
            root = Path(tmp)
            raw = root / "raw"
            snap = root / "snap"
            ok = f"TARGET 1chip [0]\nINITIAL {WEIGHTS}\nFIXTURE 1 a\nREPLAY STATE 1 b\n"
            raw.write_text(ok + "FIXTURE 2 z\n")
            snap.write_text(ok)
            audit(root, raw, snap)
            with self.assertRaises(ValueError):
                audit(root, raw)
            for v in [ok[:-1], ok + "FIXTURE 2 z\n", ok.replace("1 b", "1 c")]:
                snap.write_text(v)
                with self.assertRaises(ValueError):
                    audit(root, raw, snap)
            for v in [
                ok.replace("1 b", "1 c"),
                ok.replace("a\n", "a\nTraceback (\n"),
                ok + ok,
            ]:
                raw.write_text(v)
                snap.write_text(v)
                with self.assertRaises(ValueError):
                    audit(root, raw, snap)
