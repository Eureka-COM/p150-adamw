"""Negative controls for the FP32 writer and G3 payload accounting."""

import contextlib
import hashlib
import io
import unittest
from unittest.mock import patch

from audit_fill import events, pages, probe, probe_sequence, validate


class TestFillAudit(unittest.TestCase):
    def test_probe(self):
        rows = ["TARGET 1chip [0]", *probe_sequence(), "EXIT 0"]
        self.assertEqual(rows[-2], "PASS FILL 56 477764 239036")
        with contextlib.redirect_stdout(io.StringIO()):
            probe(rows)
            for bad in (
                rows[:-1],
                [*rows, "EXIT 0"],
                ["TT_FATAL", *rows],
                ["Traceback (", *rows],
            ):
                with self.assertRaises(ValueError):
                    probe(bad)
            for i in range(1, 57):
                for j in (4, 5):
                    fields = rows[i].split()
                    fields[j] = f"{int(fields[j], 16) ^ 1:064x}"
                    with self.assertRaises(ValueError):
                        probe(rows[:i] + [" ".join(fields)] + rows[i + 1 :])

    def test_padded_pages(self):
        trace = ["scan_link 1 1 1 2 3f800000 1"] * 33
        data = bytes.fromhex("0000803f") + bytes(4092)
        env = "PASS environment 1chip {'torch': '2.11.0+cpu', 'safetensors': '0.8.0'}"
        rows = [
            env,
            "TARGET 1chip [0]",
            *[
                f"PAGES {n} {n * 2} {n * 1024} {hashlib.sha256(data * n).hexdigest()}"
                for n in (32, 33)
            ],
            "PASS PAGES 33 66 33726",
            "EXIT 0",
        ]
        with (
            patch("audit_fill.locked_trace", return_value=trace),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            pages(rows, None)
            pages(rows[1:], None)
            for bad in (
                [env, *rows],
                ["PASS fake", *rows],
                rows[:2] + rows[3:],
                [*rows[:3], rows[3][:-1] + "X", *rows[4:]],
                [*rows[:-1], "EXIT 1"],
                [rows[1], env, *rows[2:]],
            ):
                with self.assertRaises(ValueError):
                    pages(bad, None)

    def test_events(self):
        a = "hybrid_block 1 1 64 544 00000000 0"
        b = "scan_link 1 16 32 32 3f800000 1"
        head = "BEGIN LINKED 1"
        end = "DONE LINKED 1"
        rows = [head, "FILL 1 1 " + a, "FILL 1 2 " + b, "FILLED 1 device 2 51200", end]
        ref, counts = events(rows, 1, "device")
        self.assertEqual(counts, {"hybrid_block": 34816, "scan_link": 16384})
        self.assertEqual(ref, [a, b])
        with contextlib.redirect_stdout(io.StringIO()):
            validate(rows, 1, 1, "device", ref)
            validate([head, end], 1, 1, None, None)
            for mode in (None, "host"):
                with self.assertRaises(ValueError):
                    validate(rows, 1, 1, mode, ref)
            for i in range(len(rows)):
                for replacement in ([], [rows[i], rows[i]], [" " + rows[i]]):
                    with self.assertRaises(ValueError):
                        validate(
                            rows[:i] + replacement + rows[i + 1 :], 1, 1, "device", ref
                        )
            for before, after in (
                ("00000000", "80000000"),
                ("3f800000", "7fc00000"),
                ("3f800000", "7f800000"),
                ("1 16 32 32", "1 8 64 32"),
                ("FILL 1 2", "FILL 2 2"),
                ("1 1 64", "1 1 0"),
                ("51200", "51201"),
                ("scan_link", "other"),
                ("3f800000 1", "3f800000 0"),
            ):
                with self.assertRaises(ValueError):
                    validate(
                        [r.replace(before, after) for r in rows], 1, 1, "device", ref
                    )
