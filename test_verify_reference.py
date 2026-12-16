"""The standalone check passes on recorded tables and fails on tampered ones."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import adamw_launcher
import verify_raw
import verify_reference

HERE = Path(__file__).resolve().parent
CANDIDATE = "81e13e51fdc8a183ad1fb8e592b5a77c3770db14920f7800151cb51071993716"
PREVIOUS_V105_CANDIDATE = "5e231eb20e6af0be352478dc9185221c4a676c18c644272a7b958c3b7d74d11f"


class VerifyReference(unittest.TestCase):
    def run_quiet(self, fn, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = fn(*args, **kwargs)
        return code, out.getvalue()

    def test_recorded_table_passes(self):
        code, out = self.run_quiet(verify_reference.main, HERE / "evidence" / "challenge106.tsv")
        self.assertEqual(code, 0)
        self.assertIn("words 540,672  mismatched 0", out)

    def test_round108_tables_pass(self):
        m_c108, out_c = self.run_quiet(verify_reference.verify_challenge108)
        self.assertEqual(m_c108, 0)
        self.assertIn("words 540,672 (x2 paths)  mismatched 0", out_c)

        m_n108, out_n = self.run_quiet(verify_reference.verify_nasty108)
        self.assertEqual(m_n108, 0)
        self.assertIn("words 1,327,104 (x2 paths)  mismatched 0", out_n)

        m_u108, out_u = self.run_quiet(verify_reference.verify_unseen108)
        self.assertEqual(m_u108, 0)
        self.assertIn("words 1,327,104 (x2 paths)  mismatched 0", out_u)

    def test_one_changed_hash_fails(self):
        lines = (HERE / "evidence" / "challenge106.tsv").read_text(encoding="utf-8").splitlines(True)
        cells = lines[200].split("\t")
        cells[-1] = ("0" if cells[-1][0] != "0" else "1") + cells[-1][1:]
        lines[200] = "\t".join(cells)
        with tempfile.TemporaryDirectory() as d:
            table = Path(d) / "challenge106.tsv"
            table.write_text("".join(lines), encoding="utf-8")
            code, out = self.run_quiet(verify_reference.main, table)
        self.assertEqual(code, 1)
        self.assertEqual(out.count("MISMATCH"), 1)

    def test_one_changed_nasty108_foreach_hash_fails(self):
        lines = (HERE / "evidence" / "nasty108.tsv").read_text(encoding="utf-8").splitlines(True)
        cells = lines[500].split("\t")
        cells[5] = ("0" if cells[5][0] != "0" else "1") + cells[5][1:]
        lines[500] = "\t".join(cells)
        with tempfile.TemporaryDirectory() as d:
            table = Path(d) / "nasty108.tsv"
            table.write_text("".join(lines), encoding="utf-8")
            mismatched, out = self.run_quiet(verify_reference.verify_nasty108, table)
        self.assertEqual(mismatched, 1)
        self.assertEqual(out.count("MISMATCH nasty108"), 1)

    def test_kernel_file_is_the_certified_candidate(self):
        data = (HERE / "adamw_kernel.cpp").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), CANDIDATE)

    def test_proof108_manifest_matches_repo_files(self):
        manifest = json.loads((HERE / "evidence" / "proof108.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["kernel"]["sha256"], CANDIDATE)
        self.assertEqual(manifest["kernel"]["previous_v105_sha256"], PREVIOUS_V105_CANDIDATE)
        for name, digest in manifest["tables"].items():
            actual = hashlib.sha256((HERE / "evidence" / name).read_bytes()).hexdigest()
            self.assertEqual(actual, digest, name)

    def test_launcher_20_word_args_and_mode_validation(self):
        src = adamw_launcher.kernel_source(verify_sha256=True)
        self.assertEqual(hashlib.sha256(src.encode("utf-8")).hexdigest(), CANDIDATE)
        for mode, code in (("single", 0), ("foreach", 1)):
            args = adamw_launcher.runtime_args([1, 2, 3, 4, 5, 6, 7], 8, 0, 1, 32, 32, 1, mode=mode)
            self.assertEqual(len(args), 20)
            self.assertEqual(args[19], code)
        self.assertEqual(adamw_launcher.next_step(2**24), float(2**24))
        with self.assertRaises(ValueError):
            adamw_launcher.coefficients(1, mode="fused")

    def test_verify_raw_rejects_tampered_round108_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "nasty-gpu-single.bin").write_bytes(b"\x00" * 16)
            code, out = self.run_quiet(verify_raw.main, root)
        self.assertEqual(code, 1)
        self.assertIn("FAIL hash nasty-gpu-single.bin", out)


if __name__ == "__main__":
    unittest.main()
