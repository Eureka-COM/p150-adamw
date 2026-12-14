import tempfile
import unittest
from pathlib import Path

from audit_linked_chain import FILES, manifest, sha, terms


class Sequence(unittest.TestCase):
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
