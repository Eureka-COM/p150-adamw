"""The standalone check passes on the recorded table and fails on a tampered one."""

import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path

import verify_reference

HERE = Path(__file__).resolve().parent
CANDIDATE = "5e231eb20e6af0be352478dc9185221c4a676c18c644272a7b958c3b7d74d11f"


class VerifyReference(unittest.TestCase):
    def run_quiet(self, table):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = verify_reference.main(table)
        return code, out.getvalue()

    def test_recorded_table_passes(self):
        code, out = self.run_quiet(HERE / "evidence" / "challenge106.tsv")
        self.assertEqual(code, 0)
        self.assertIn("words 540,672  mismatched 0", out)

    def test_one_changed_hash_fails(self):
        lines = (HERE / "evidence" / "challenge106.tsv").read_text(encoding="utf-8").splitlines(True)
        cells = lines[200].split("\t")
        cells[-1] = ("0" if cells[-1][0] != "0" else "1") + cells[-1][1:]
        lines[200] = "\t".join(cells)
        with tempfile.TemporaryDirectory() as d:
            table = Path(d) / "challenge106.tsv"
            table.write_text("".join(lines), encoding="utf-8")
            code, out = self.run_quiet(table)
        self.assertEqual(code, 1)
        self.assertEqual(out.count("MISMATCH"), 1)

    def test_kernel_file_is_the_certified_candidate(self):
        data = (HERE / "adamw_kernel.cpp").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), CANDIDATE)


if __name__ == "__main__":
    unittest.main()
