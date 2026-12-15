"""Device-free checks for the zero-gradient evidence and its falsifiers."""

import csv
import json
import math
import struct
import unittest

from audit102 import (
    HERE,
    PARAMS,
    SIZE,
    STEPS,
    N,
    check_pair,
    check_transition,
    f32,
    inputs,
    sha,
)


class Zero(unittest.TestCase):
    def test_fixture(self):
        weight, grads = inputs()
        self.assertEqual(len(weight), SIZE)
        self.assertEqual([x == bytes(SIZE) for x in grads], [True, False, True, True])
        signs = {x > 0 for (x,) in struct.iter_unpack("<f", grads[1]) if x}
        self.assertEqual(signs, {True, False})
        self.assertTrue(
            all(x and math.isfinite(x) for (x,) in struct.iter_unpack("<f", grads[1]))
        )

    def test_seals_and_coverage(self):
        pins = json.loads((HERE / "zero102.json").read_text())
        cuda, sim = [pins[k] for k in sorted(pins)]
        lines = (HERE / "audit102.log").read_text().splitlines()
        data = (HERE / "zero102.tsv").read_bytes()
        self.assertEqual(lines[-1], "PASS " + sha(data))
        rows = iter(csv.DictReader(data.decode().splitlines(), delimiter="\t"))
        for n, tag in enumerate(STEPS, 1):
            digest = cuda[f"cuda/{n}.bin"]
            self.assertEqual(sim[f"simulate/{n}.bin"], digest)
            self.assertEqual(
                lines[n].split()[:5], ["MATCH", str(n), tag, str(3 * N), digest]
            )
            pos = 0
            for k in "wmv":
                for name, _, shape in PARAMS.values():
                    r = next(rows)
                    self.assertEqual(
                        tuple(r.values())[:6],
                        (str(n), tag, k, name, str(pos), str(math.prod(shape))),
                    )
                    self.assertRegex(r["shared_sha256"], "^[0-9a-f]{64}$")
                    pos += 4 * math.prod(shape)
            self.assertEqual(pos, 3 * SIZE)
        self.assertIsNone(next(rows, None))

    def test_pair(self):
        for a, b in [
            (bytes(4), struct.pack("<f", -0.0)),
            (bytes(4), bytes(3)),
            (b"\1\0\0\0", bytes(4)),
        ]:
            with self.assertRaises(ValueError):
                check_pair(a, b, 4, "bits")
        for v in (float("inf"), float("nan")):
            data = struct.pack("<f", v)
            with self.assertRaisesRegex(ValueError, "finite"):
                check_pair(data, data, 4, "bits")

    def test_no_weight_decay(self):
        with self.assertRaisesRegex(ValueError, "cold"):
            check_transition((1, 0, 0), (1, 0, 0), 1)

    def test_missing_pulse(self):
        with self.assertRaisesRegex(ValueError, "pulse"):
            check_transition((1, 0, 0), (0.9, 0, 0), 2)

    def test_history(self):
        old = (1, 1, 1)
        m, v = f32(1 - f32(0.1)), f32(0.99)
        self.assertTrue(check_transition(old, (0.8, m, v), 3))
        for row, reason in [
            ((1, 0, 0), "history"),
            ((1, 1, 1), "history"),
            ((1, 0.8, v), "recurrence"),
            ((f32(1 - 5e-6), m, v), "weight history"),
        ]:
            with self.assertRaisesRegex(ValueError, reason):
                check_transition(old, row, 4)
