"""Tests for distinguishing AdamW formulae and rejecting misleading comparisons."""

import csv
import struct
import unittest
from pathlib import Path

from snapshot67 import sha

import audit105 as a
import boundary105 as b
import oracle105
import regression105


class Boundary(unittest.TestCase):
    def test_old_writer_unchanged(self):
        self.assertEqual(sha(b.special103.source().encode()), b.WRITER)
        with self.assertRaisesRegex(RuntimeError, "stop"), regression105.selected():
            self.assertEqual(
                sha(b.special103.source().encode()), regression105.CANDIDATE
            )
            raise RuntimeError("stop")
        self.assertEqual(sha(b.special103.source().encode()), b.WRITER)

    def test_case_count(self):
        self.assertEqual(len(set(b.LABELS)), 32)
        for key in b.LABELS:
            data = b.vector(a.SEED, key, 0)
            self.assertEqual([len(t) for t in data], [4096] * 3)
            for n in range(1, 5):
                self.assertEqual(len(b.vector(a.SEED, key, n)), 4096)

    def test_beta_zero(self):
        key = "A_beta0"
        first = oracle105.advance(
            b.vector(a.SEED, key, 0), b.vector(a.SEED, key, 1), "beta0", 1, True
        )
        m = []
        for version in (False, True):
            state = oracle105.advance(
                first, b.vector(a.SEED, key, 2), "beta0", 2, version
            )
            m.append(struct.unpack_from("<I", state[1])[0])
        self.assertEqual(m, [0, 0x30800000])

    def test_min_subnormal(self):
        for group in "AB":
            k = group + "_v_boundary"
            state = oracle105.advance(
                b.vector(a.SEED, k, 0), b.vector(a.SEED, k, 1), "v_boundary", 1, True
            )
            self.assertEqual(struct.unpack_from("<4I", state[2]), (0, 1, 0, 1))

    def test_zero_sign(self):
        for name in ("sign_half", "sign0", "sign_base"):
            k = "A_" + name
            state = oracle105.advance(
                b.vector(a.SEED, k, 0), b.vector(a.SEED, k, 1), name, 1, True
            )
            w, m = [struct.unpack_from("<8I", x) for x in state[:2]]
            self.assertEqual((w[3], m[3]), (b.SIGN, 0))
            self.assertEqual(
                (w[7], m[7]), (b.SIGN, 0) if name == "sign_base" else (0, b.SIGN)
            )

    def test_nonfinite_rejected(self):
        with self.assertRaisesRegex(ValueError, "unexpected nonfinite"):
            a.verify_exceptions(struct.pack("<I", a.NAN) * 393216)

    def test_malformed_or_missing(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            a.difference(bytes(64), bytes(64))
        self.assertEqual(
            a.difference(bytes(4096), struct.pack("<I", b.SIGN) + bytes(4092)), (1, 1)
        )

    def test_exception_locations(self):
        self.assertIsNone(a.exceptional("B_nonfinite", 2, 0, "w"))
        self.assertEqual(a.exceptional("B_nonfinite", 2, 1, "w"), a.NAN)
        self.assertEqual(a.exceptional("A_eps_zero", 1, 1, "w"), a.NAN)
        self.assertIsNone(a.exceptional("A_eps_zero", 1, 1, "m"))

    def test_published(self):
        from transcript106 import report

        raw = Path(__file__).with_name("boundary105.tsv").read_bytes()
        report(raw, Path(__file__).with_name("audit105.log").read_text())
        self.assertEqual(
            Path(__file__).with_name("audit105.log").read_text().splitlines()[-1],
            "PASS " + sha(raw),
        )
        rows = list(csv.DictReader(raw.decode().splitlines(), delimiter="\t"))
        expected = {
            (k[:1], k[2:], str(n), f)
            for k in b.LABELS
            for n in range(1, 5)
            for f in "wmv"
        }
        self.assertEqual(len(rows), 384)
        for r in rows:
            expected.remove(tuple(r[x] for x in ("sample", "case", "step", "field")))
            self.assertEqual((r["words"], r["candidate_diff"]), ("1024", "0"))
            self.assertEqual(
                r["old_sha256"] == r["cuda_candidate_sha256"], int(r["old_diff"]) == 0
            )
        self.assertFalse(expected)
        self.assertEqual(sum(int(r["old_diff"]) for r in rows), 16694)
