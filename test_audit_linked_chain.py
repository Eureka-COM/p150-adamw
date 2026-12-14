import tempfile
import unittest
from pathlib import Path

from audit_linked_chain import FILES, manifest, sha, terms, witness


class Sequence(unittest.TestCase):
    def test_witness(self):
        rows = Path(__file__).with_name("cpu22.log").read_text().splitlines()
        for n in range(2, 101):
            lines = [rows[2 * n - 4], *rows[2 * n - 2 : 2 * n]]
            stamp = lines[2].split()[-1]
            witness(lines, n, stamp, rows)
            for bad in (
                lines[::-1][:1],
                lines + lines,
                [lines[0] + "0", *lines[1:]],
                lines[1:],
            ):
                with self.assertRaises(ValueError):
                    witness(bad, n, stamp, rows)
            with self.assertRaises(ValueError):
                witness(lines, n, "0" * 64, rows)

    def test_terms(self):
        rows = [f"TERM {key} 8192 8192 -" for key in ("down", "left", "right")] + [
            "EXIT 0"
        ]
        terms(rows)
        for bad in (
            rows[1:],
            [rows[0], *rows],
            rows[::-1],
            [rows[0].replace("8192", "8191", 1), *rows[1:]],
            ["EXIT 1", *rows],
            ["Traceback (most recent call last)", *rows],
        ):
            with self.assertRaises(ValueError):
                terms(bad)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            inventory = path / "SHA256SUMS"
            rows = []
            for name in sorted(FILES):
                (path / name).write_text(name)
                rows.append(f"{sha(path / name)}  /old/dir/{name}\n")
            inventory.write_text("".join(rows))
            manifest(path)
            for bad in (rows[1:], [rows[0], *rows], rows + ["a  /extra\n"]):
                inventory.write_text("".join(bad))
                with self.assertRaises(ValueError):
                    manifest(path)
            inventory.write_text("".join(rows))
            (path / "raw.log").write_text("edited")
            with self.assertRaises(ValueError):
                manifest(path)


class Progress(unittest.TestCase):
    def test_complete_only(self):
        from follow_linked import progress

        events = "time COMPLETE 5 STATE 5 abc\ntime BEGIN 6 abc\n"
        self.assertEqual(progress(events + "time COMPLETE 6"), (5, []))
        self.assertEqual(progress(events + "time COMPLETE 6 STATE 6 def\n")[0], 6)
        self.assertEqual(progress(events + "time FAILED 6 1\n")[1], ["FAILED 6 1\n"])
        for i in (5, 7):
            with self.assertRaises(ValueError):
                progress(events + f"time COMPLETE {i} STATE {i} def\n")
