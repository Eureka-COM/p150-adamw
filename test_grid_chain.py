"""Reject cross-run, partial, duplicated and failed grid-chain evidence."""

import unittest

import torch

from audit_grid_chain import sections
from linked_step import resume
from live_update import reference


class TestGrid(unittest.TestCase):
    def test_initial(self):
        state = resume(None, 1)
        reference_state, *_ = reference(1)
        for x, y in zip(state, reference_state, strict=True):
            self.assertTrue(torch.equal(x.view(torch.int32), y.view(torch.int32)))
            self.assertFalse(x[199976:].view(torch.int32).any())
        self.assertFalse(state[1].view(torch.int32).any())
        self.assertFalse(state[2].view(torch.int32).any())
        for p, n in ((None, 0), (None, 2), ("prior", 1)):
            with self.assertRaises(ValueError):
                resume(p, n)

    def test_log(self):
        lines = [
            "TARGET 1chip [0]",
            "BEGIN LINKED 1",
            "EXP GRID 128",
            "DOT scan.forward 32 32",
            "WINDOW FORWARD " + "a" * 64,
            "DOT scan.du 32 32",
            "DOT scan.da 32 32",
            "FF dlog 768 768 -",
            "WINDOW REVERSE",
            "MATCH 1",
            "DONE LINKED 1",
        ]
        root = [
            "DEVICE LOSS 1",
            "EXACT profile.sqrt 200704 200704 -",
            "DEVICE ROOT 1",
            "DONE LIVE UPDATE 1",
        ]
        valid = lines[:-2] + root + lines[-2:]
        powered = (
            valid[:2]
            + ["POWER FORWARD 1"]
            + valid[2:5]
            + [
                "KEY short.beta 256 256 -",
                "KEY short.gain 4 4 -",
                "KEY long.beta 256 256 -",
                "KEY long.gain 4 4 -",
                "POWER REVERSE 1",
            ]
            + valid[5:]
        )
        self.assertEqual(
            len(list(sections(powered, 1, True, device_root=True, device_power=True))),
            1,
        )
        for i in [2, 6, 7, 8, 9, 10]:
            for change in ([], [" " + powered[i]], [powered[i]] * 2):
                with self.assertRaises(ValueError):
                    list(
                        sections(
                            powered[:i] + change + powered[i + 1 :],
                            1,
                            True,
                            device_root=True,
                            device_power=True,
                        )
                    )
        self.assertEqual(len(list(sections(valid, 1, True, device_root=True))), 1)
        with self.assertRaises(ValueError):
            list(sections(valid, 1, True))
        for wrong in (
            [],
            root[1:],
            root[::-1],
            root + root,
            [" " + root[0]] + root[1:],
        ):
            with self.assertRaises(ValueError):
                list(
                    sections(lines[:-2] + wrong + lines[-2:], 1, True, device_root=True)
                )
        self.assertEqual(len(list(sections(lines, 1, True))), 1)
        self.assertEqual(len(list(sections(lines + ["EXIT 0"], 1, False))), 1)
        for part in (
            lines,
            lines + ["EXIT 1"],
            lines + ["EXIT 0", "EXIT 0"],
            lines + ["EXP GRID 128", "EXIT 0"],
            ["Traceback ("] + lines + ["EXIT 0"],
            lines[:2] + lines[3:] + ["EXIT 0"],
            lines[:2] + [lines[3], lines[2]] + lines[4:] + ["EXIT 0"],
        ):
            with self.assertRaises(ValueError):
                list(sections(part, 1, False))

    def test_shift(self):
        from audit_shift import markers

        def audit(lines, enabled=True, mask=False):
            return list(
                sections(
                    lines,
                    1,
                    True,
                    device_root=True,
                    device_power=True,
                    device_shift=enabled,
                    device_mask=mask,
                )
            )

        lines = ["TARGET 1chip [0]"] + markers(1)
        i = lines.index("EXP GRID 128") + 1
        lines[i:i] = ["DOT scan.forward 32 32", "WINDOW FORWARD " + "a" * 64]
        i = lines.index("DEVICE LOSS 1")
        lines[i:i] = [
            "DOT scan.du 32 32",
            "DOT scan.da 32 32",
            "FF dlog 768 768 -",
            "WINDOW REVERSE",
        ]
        lines[-1:-1] = ["MATCH 1", "DONE LIVE UPDATE 1"]
        self.assertEqual(len(audit(lines)), 1)
        with self.assertRaises(ValueError):
            audit(lines, False)
        for i, line in enumerate(lines):
            if line.startswith(
                ("SHIFT ", "EXACT shift.", "FF dnext ", "FF dxv ", "FF dvalue_interp ")
            ):
                for altered in ([], [" " + line], [line, line], [line + " changed"]):
                    with self.assertRaises(ValueError):
                        audit(lines[:i] + altered + lines[i + 1 :])
        masked = list(lines)
        masked.insert(masked.index("POWER FORWARD 1"), "VISIBILITY counts 512")
        for scope in ("short", "long"):
            i = masked.index(f"KEY {scope}.gain 4 4 -")
            masked[i:i] = [
                f"VISIBILITY forward {scope}",
                f"KEY {scope}.probability 16384 16384 -",
            ]
        i = masked.index("SHIFT REVERSE")
        masked[i:i] = [
            "FF ds 32768 32768 -",
            "VISIBILITY reverse",
            "FF dq 16384 16384 -",
        ]
        self.assertEqual(len(audit(masked, mask=True)), 1)
        with self.assertRaises(ValueError):
            audit(masked)
        for i, line in enumerate(masked):
            if line.startswith("VISIBILITY"):
                for replacement in ([], [line, line], [" " + line]):
                    with self.assertRaises(ValueError):
                        audit(masked[:i] + replacement + masked[i + 1 :], mask=True)


class TestProjection(unittest.TestCase):
    def test_route(self):
        from audit_grid_chain import verify_projection

        rows = [
            "PROJECTION SPLIT 1",
            "EXP GRID 128",
            "KEY short.packed 8192 8192 -",
            "KEY long.packed 8192 8192 -",
            "PROJECTION MERGE 1",
            "FF core.bridge 16384 16384 -",
            "PROJECTION CONSUME 1",
            "POWER REVERSE 1",
            "BANDWIDTH DEVICE 1 8",
            "FF dbandwidth_bias 8 8 -",
            "FF dbandwidth_scale 8 8 -",
            "FF dbandwidth_exponent 8 8 -",
        ]
        verify_projection(rows, 1)
        for i in range(len(rows)):
            for replacement in [[], [rows[i], rows[i]], [" " + rows[i]]]:
                with self.assertRaises(ValueError):
                    verify_projection(rows[:i] + replacement + rows[i + 1 :], 1)
        with self.assertRaises(ValueError):
            verify_projection(rows, 2)
        with self.assertRaises(ValueError):
            verify_projection(rows[::-1], 1)


class TestTransferWitnesses(unittest.TestCase):
    def test_all_pairs_and_faults(self):
        from audit_grid_chain import HERE, check_transfers, transfer_records

        ref = transfer_records(HERE / "transfers43.log")
        rows = []
        for n in range(1, 101):
            h, d = ref[n, "h"], ref[n, "dcore"]
            block = [
                f"LAYER NORMALIZED {n} {h}",
                f"HASH dcore {d}",
                f"DCORE STORE {n}",
                f"DCORE {n} {d}",
                f"DCORE TAKE {n}",
                *(
                    f"LAYER TAKE {n} {k} {ref[n, k]}"
                    for k in ("h", "dh", "skip", "output")
                ),
            ]
            check_transfers(block, n, n, ref)
            rows.extend(block)
            for k in ("h", "dcore", "dh", "skip", "output"):
                old = ref[n, k]
                bad = f"{int(old, 16) ^ 1:064x}"
                with self.assertRaises(ValueError):
                    check_transfers([r.replace(old, bad) for r in block], n, n, ref)
            for changed in (
                block[1:],
                block + [block[-1]],
                block[::-1],
                [" " + block[0]] + block[1:],
            ):
                with self.assertRaises(ValueError):
                    check_transfers(changed, n, n, ref)
        check_transfers(rows, 1, 100, ref)
        with self.assertRaises(ValueError):
            check_transfers(rows, 1, 99, ref)

    def test_corrupt_reference(self):
        from unittest.mock import Mock

        from audit_grid_chain import HERE, transfer_records

        path = Mock()
        data = (HERE / "transfers43.log").read_bytes()
        path.read_bytes.return_value = data[:-2] + b"X\n"
        with self.assertRaises(ValueError):
            transfer_records(path)
