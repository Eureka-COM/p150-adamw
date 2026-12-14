import unittest
from collections import Counter
from pathlib import Path

from audit_meter import audit, expected
from meter_fill import verify_delta


class TestPayload(unittest.TestCase):
    def test_reset(self):
        start = Counter(rep_calls=3, rep_bytes=8, read_calls=2, read_bytes=16)
        verify_delta(start, start.copy())
        end = start + Counter(rep_calls=1, rep_bytes=32)
        verify_delta(start, end, "rep", 32)
        for changed in (
            end,
            Counter(),
            start + Counter(read_calls=1),
            start + Counter(shard_bytes=4),
        ):
            with self.assertRaises(ValueError):
                verify_delta(start, changed)
        with self.assertRaises(ValueError):
            verify_delta(start, end, "rep", 31)

    def test_transcript(self):
        rows = expected(Path(__file__).with_name("fills44.tsv"))
        result = audit(rows, rows)
        self.assertTrue(result[0].startswith("TOTAL host 436 15625056 436 15625056 "))
        self.assertTrue(result[1].startswith("TOTAL device 0 0 436 15625056 "))
        self.assertEqual(result[0].split()[-1], result[1].split()[-1])
        self.assertEqual(result[2], "PASS literal payload 436")
        for i, row in enumerate(rows):
            if not row.startswith(
                ("TOTAL", "API host 1 ", "API device 436 ", "PASS", "EXIT", "TARGET")
            ):
                continue
            for replacement in ([], [row, row], [" " + row], [row + "x"]):
                with self.assertRaises(ValueError):
                    audit(rows[:i] + replacement + rows[i + 1 :], rows)
