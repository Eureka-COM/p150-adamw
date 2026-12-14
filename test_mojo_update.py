import hashlib
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import torch

import mojo_update as cell


class TestCell(unittest.TestCase):
    def test_certified_cells(self):
        for step in (1, 51):
            state, co = cell.inputs(step), cell.coefficients(step)
            ref = cell.update(state, co, cell.fused, cell.rounded_root, torch.div)
            digest = hashlib.sha256(cell.evidence(state, co, ref)).hexdigest()
            self.assertEqual(digest, cell.CERTIFIED[step])
            self.assertTrue(torch.all(ref["denom"] > 0))
            if step == 1:
                self.assertEqual(cell.encode(ref["m"].flatten()[0]), "3dccccd0")
                self.assertEqual(cell.encode(ref["v"].flatten()[0]), "3c23d700")
                self.assertEqual(ref["sqrt"].flatten()[1], 0)

    def test_sequence(self):
        self.assertEqual(sum(1 for _ in cell.sequence()), 100)

    def test_bad_evidence(self):
        a = torch.zeros(cell.SHAPE)
        with redirect_stdout(StringIO()):
            self.assertFalse(cell.compare(1, "sign", {"x": -a}, {"x": a}))
        for bad in ({}, {"x": a.double()}, {"x": a.flatten()}, {"x": a * float("inf")}):
            with self.assertRaises(ValueError):
                cell.compare(1, "bad", bad, {"x": a})

    def test_checkpoint(self):
        state = cell.inputs(51)[:3]
        data = cell.checkpoint(state)
        self.assertEqual(cell.checkpoint(cell.restore(data, state)), data)
        for bad in (
            data[:-1],
            data + b"x",
            data.replace(b"next=51", b"next=52"),
            cell.checkpoint(state[::-1]),
            data[:-1] + bytes([data[-1] ^ 1]),
        ):
            with self.assertRaises(ValueError):
                cell.restore(bad, state)

    def test_log(self):
        import audit_sequence

        rows = (Path(__file__).parent / "sequence.log").read_text().splitlines()
        audit_sequence.audit(rows)
        for bad in (
            rows[:-1],
            rows + [rows[0]],
            rows[::-1],
            [rows[0].replace("1024", "1023")] + rows[1:],
        ):
            with self.assertRaises(ValueError):
                audit_sequence.audit(bad)
