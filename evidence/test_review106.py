"""Adversarial checks of the audit semantics, including post-hash mutations."""

import struct
import unittest
from pathlib import Path

from snapshot67 import sha

import audit106
import challenge106 as c
import exact106
import integer106 as f
import oracle105
import transcript106 as t

HERE = Path(__file__).resolve().parent


class Transcript(unittest.TestCase):
    def test_mapped_and_order(self):
        m = f"MAPPED 17 {t.batch103.SIM} {t.regression105.CANDIDATE}"
        rows = [m, *(["READBACK x"] * 3), *(["READBACK x", "STEP 1 x"] * 8), "DONE g3"]
        t.trace105("\n".join(rows), "g3")
        for mutation in [
            [m[:-64] + "0" * 64, *rows[1:]],
            [" ROW x", *rows],
            rows + ["DONE fake"],
            [*rows[:-1], "DONE fake", rows[-1]],
            rows[:3] + rows[4:],
            rows[:4] + ["UNKNOWN event"] + rows[4:],
            [m, *rows[1:4], rows[5], rows[4], *rows[6:]],
        ]:
            with self.assertRaises(ValueError):
                t.trace105("\n".join(mutation), "g3")

    def test_exit(self):
        for bad in ("EXIT 0\nEXIT 0", "EXIT 1\nEXIT 0", " EXIT 0", "EXIT 0\nextra"):
            with self.assertRaises(ValueError):
                t.launch_events("JOB x g3 y\n" + bad, "g3")

    def test_resealed_summary(self):
        data = (HERE / "boundary105.tsv").read_bytes()
        log = (HERE / "audit105.log").read_text()
        t.report(data, log)
        fake = log.replace("G3 4799424", "G3 FAIL")
        with self.assertRaisesRegex(ValueError, "result lines"):
            t.report(data, fake)
        lines = data.decode().splitlines()
        fields = lines[1].split("\t")
        fields[6] = "1025"
        lines[1] = "\t".join(fields)
        wrong = ("\n".join(lines) + "\n").encode()
        with self.assertRaisesRegex(ValueError, "word count"):
            t.report(wrong, log.replace(sha(data), sha(wrong)))

    def test_warm(self):
        w, g, state = b"seed", b"gradient", b"saved state"
        rows = [f"MAPPED 1 {t.batch103.SIM} {t.regression105.CANDIDATE}"]
        rows.extend(
            "TRANSFER " + sha(data)
            for data in (w, bytes(audit106.SIZE), bytes(audit106.SIZE), g)
        )
        rows.extend(
            [
                "WARM "
                + sha(state)
                + " "
                + " ".join(map(str, audit106.coefficients(1))),
                "COMPLETE warm",
            ]
        )
        audit106.warm_events(rows, w, g, state)
        for x, y in [(w, b"Gradient"), (b"Seed", g)]:
            with self.assertRaises(ValueError):
                audit106.warm_events(rows, x, y, state)
        with self.assertRaises(ValueError):
            audit106.warm_events(rows, w, g, b"Saved state")
        rows[-2] = rows[-2].replace("3123626814", "3121336165")
        with self.assertRaises(ValueError):
            audit106.warm_events(rows, w, g, state)


class Arithmetic(unittest.TestCase):
    def test_nan_over_zero(self):
        state = (bytes(4096), struct.pack("<I", f.NAN) * 1024, bytes(4096))
        out = oracle105.advance(state, bytes(4096), "eps_zero", 1, True)
        self.assertEqual(out[0], state[1])
        self.assertEqual(f.div(f.NAN, 0), f.NAN)

    def test_signed_tie(self):
        self.assertEqual(f.mul(f.SIGN, f.ONE), f.SIGN)
        self.assertEqual(f.fma(f.SIGN, f.ONE, 0), 0)
        self.assertEqual(f.round_ratio(1, 2), 0)
        self.assertEqual(f.round_ratio(3, 2), 2)
        self.assertEqual(f.round_ratio(5, 2), 2)
        self.assertEqual(f.round_ratio(2**24 + 1, 1), 2**24)
        self.assertEqual(f.div(f.SIGN, 0), f.NAN)

    def test_coefficients(self):
        values = [f.constants(a, 0.99, 1)[0] for a in exact106.BETAS]
        self.assertEqual(values[4:8], [0x3F000000] * 3 + [0x3EFFFFFF])
        self.assertEqual(f.constants(0.35, 0.99, 1)[1], 0x3EB33334)
        cfg = f.constants(0.5 + 2**-26, 0.99, 1)
        self.assertEqual(f.step(0, f.ONE, 0, 0xB3800000, cfg, True)[1], 0x3EFFFFFE)
        self.assertEqual(f.step(0, f.ONE, 0, 0xB3800000, cfg, False)[1], 0x3F000000)

    def test_finite_subtraction_overflow(self):
        # Diagnostic for the integer model only, not a measured CUDA case.
        for a, value in (
            (0, f.NAN),
            (0.25, f.SIGN | f.INF),
            (0.5, f.SIGN | f.INF),
            (0.9, f.INF),
        ):
            self.assertEqual(
                f.step(0, 0xFF7FFFFF, 0, 0x7F7FFFFF, f.constants(a, 0.99, 1), True)[1],
                value,
            )

    def test_subnormal(self):
        self.assertEqual(f.sqrt(0x3F800000), f.ONE)
        self.assertEqual(f.sqrt(0x80000000), f.SIGN)
        self.assertEqual(f.sqrt(1), 0x1A3504F3)
        self.assertEqual(f.sqrt(f.INF), f.INF)
        self.assertEqual(f.sqrt(f.SIGN | f.ONE), f.NAN)
        self.assertEqual(f.div(1, 0x40000000), 0)
        self.assertEqual(f.div(3, 0x40000000), 2)

    def test_exception_locations(self):
        inject = [0, f.NAN, f.INF, 0x7F7FFFFF]
        good = [0, f.NAN, f.NAN, 0]
        exact106.verify_slice("special_0", 2, 1, good, inject)
        for wrong in ([f.NAN] * 4, [0, 0x7FC00000, f.NAN, 0], [0, f.NAN, f.INF, 0]):
            with self.assertRaises(ValueError):
                exact106.verify_slice("special_0", 2, 1, wrong, inject)

    def test_zero_combinations(self):
        rows = [c.vector(exact106.SEED, "zero_0", 0)[j] for j in range(2)]
        rows.extend(c.vector(exact106.SEED, "zero_0", n) for n in range(1, 5))
        profiles = zip(*(struct.unpack("<1024I", row) for row in rows), strict=True)
        self.assertEqual(len(set(profiles)), 64)
