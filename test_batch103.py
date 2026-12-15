"""Device-free controls for grouped AdamW probes and published comparisons."""

import csv
import struct
import unittest
from collections import Counter

import adam52
import audit103 as a
import batch103 as b
import special103


class Controls(unittest.TestCase):
    def test_inputs(self):
        for k in b.KEYS:
            for n in range(1, 5):
                g = b.gradient(k, n)
                if k == "none" and n in (1, 3):
                    self.assertIsNone(g)
                else:
                    self.assertEqual(len(g), 4 * b.words(k))
        for n in (1, 3, 4):
            self.assertEqual(b.gradient("negzero", n), bytes.fromhex("00000080") * 1024)

    def test_sparse(self):
        for n, i in enumerate((0, 1023, 1024, 16383), 1):
            x = struct.unpack("<16384f", b.gradient("sparse", n))
            self.assertEqual([j for j, t in enumerate(x) if t != 0], [i])

    def test_settings(self):
        for n in (1, 2, 3, 4, 50, 100):
            self.assertEqual(b.constants("long", n), adam52.coefficients(n))
        for k in b.ALT:
            self.assertNotEqual(b.constants(k, 2), adam52.coefficients(2))
        self.assertEqual(len({b.constants(k, 2) for k in b.ALT}), 4)

    def test_oversize(self):
        for n in (0, 12287, 12289):
            with self.assertRaises(ValueError):
                a.unpack(bytes(n), ["long"], 1, 1)

    def test_signed_zero(self):
        self.assertEqual(a.match(bytes(4), bytes.fromhex("00000080")), 1)

    def test_nan(self):
        x, y = (
            struct.pack("<II", 0x7FC00000, 0x7FFFFFFF),
            struct.pack("<II", 0x7FFFFFFF, 0x7FFFFFFF),
        )
        with self.assertRaises(ValueError):
            a.match(y, y)
        self.assertEqual(a.match(x, y, True), 1)
        self.assertEqual(a.match(y, y, True), 0)

    def test_restart(self):
        chain = {(50, "long"): b"A", (51, "long"): b"B"}
        good = struct.pack("<I", 50) + b"A"
        replay = {(51, "long"): b"B"}
        a.check_restart(good, chain, replay)
        for data, tail in [
            (b"\0" + good[1:], replay),
            (good[:-1] + b"B", replay),
            (good, {}),
            (good, {(51, "long"): b"A"}),
        ]:
            with self.assertRaises(ValueError):
                a.check_restart(data, chain, tail)

    def test_kernel(self):
        self.assertEqual(
            a.sha(special103.source().encode()),
            "293d36e3004bc9ca4c560ec0dbde09fd80f60c32f35670f0ea529deeaee9a714",
        )
        self.assertEqual(a.sha(special103.tiled66.source().encode()), a.PIN)

    def test_results(self):
        with (a.HERE / "batch103.tsv").open() as fp:
            rows = list(csv.DictReader(fp, delimiter="\t"))
        wanted = {
            (role, key, str(n), field)
            for role in ("original", "extended")
            for key in (*b.KEYS, "long")
            for n in range(1, 101 if key == "long" else 5)
            for field in "wmv"
        }
        bad = Counter()
        for r in rows:
            wanted.remove(tuple(r[k] for k in ("writer", "case", "step", "field")))
            diff = int(r["different"])
            self.assertEqual(r["cuda_sha256"] == r["tt_sha256"], diff == 0)
            self.assertEqual(int(r["words"]), b.words(r["case"]))
            if diff:
                self.assertEqual(r["writer"], "original")
                bad[r["case"]] += diff
        self.assertFalse(wanted)
        self.assertEqual(bad, {"overflow": 4608, "nan": 6147, "infinity": 6147})
