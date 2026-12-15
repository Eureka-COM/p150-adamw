"""Negative controls independent of TT or GPU availability."""

import inspect
import struct
import unittest

from snapshot67 import sha

import audit104 as a
import batch103
import holdout104 as h
import independent104 as cpu

NAN = 0x7FFFFFFF
INF = 0x7F800000


def pack(*v):
    return struct.pack(f"<{len(v)}I", *v)


class Position(unittest.TestCase):
    def test_all_nan(self):
        blanket = pack(*([NAN] * 1024))
        # Both engines producing exactly the same blanket NaNs must still fail.
        for k in ("infinity", "nan", "overflow"):
            for n in (1, 2, 3, 4):
                for f in "wmv":
                    with self.assertRaisesRegex(ValueError, "nonfinite"):
                        a.check_values(k, n, f, blanket, bytes(4096))

    def test_nan_bits(self):
        for bad in (0x7FC00000, 0xFFFFFFFF, INF, 0):
            with self.assertRaisesRegex(ValueError, "exception"):
                a.check_values("nan", 3, "m", pack(0, bad), bytes(8))

    def test_infinite_moment(self):
        g = pack(0, INF | 0x80000000)
        self.assertEqual(a.check_values("infinity", 3, "m", g, g), 1)
        with self.assertRaisesRegex(ValueError, "exception"):
            a.check_values("infinity", 3, "m", pack(0, INF), g)
        self.assertEqual(a.check_values("infinity", 4, "m", pack(0, NAN), g), 1)
        with self.assertRaises(ValueError):
            a.check_values("infinity", 4, "m", g, g)

    def test_overflow(self):
        for f in "wm":
            with self.assertRaises(ValueError):
                a.check_values("overflow", 3, f, pack(0, NAN), b"")
        self.assertEqual(a.check_values("overflow", 3, "v", pack(0, INF), b""), 1)

    def test_wrong_time(self):
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            a.check_values("overflow", 2, "v", pack(0, INF), b"")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            a.check_values("sparse", 4, "v", pack(0, INF), b"")


class Inputs(unittest.TestCase):
    def test_negative_zero(self):
        data = h.sample(a.SEED, "negzero", 2)
        self.assertEqual(data, pack(0x80000000) * 1024)
        events = ["TRANSFER 2 negzero " + sha(data)]
        for raw in (
            "",
            "TRANSFER 2 negzero " + sha(bytes(len(data))),
            "\n".join(events * 2),
        ):
            with self.assertRaises(ValueError):
                a.check_events(raw, events)

    def test_none(self):
        self.assertEqual(
            [h.sample(a.SEED, "none", n) is None for n in range(1, 5)],
            [False, True, False, True],
        )
        with self.assertRaises(ValueError):
            a.check_events(
                "TRANSFER 2 none " + sha(bytes(4096)), ["TRANSFER 2 none NONE"]
            )

    def test_new_series(self):
        for k in batch103.KEYS:
            self.assertNotEqual(h.weights(a.SEED, k), batch103.initial(k))
            for n in range(1, 5):
                self.assertNotEqual(h.sample(a.SEED, k, n), batch103.gradient(k, n))

    def test_frozen_functions(self):
        text = inspect.getsource(h)
        body = text[text.index("def sequence(") : text.index("def verify_transfer(")]
        self.assertEqual(
            sha(body.encode()),
            "2dc2a9c5ffbf1abfff90ecf744e0d16f3ed527c7bd044a8e4b50b61f710db0c2",
        )

    def test_tiny_limits_of_oracle(self):
        # This checks the arithmetic oracle only, outside the hardware cases.
        v = []
        for exp in (-72, -71):
            data = cpu.update(
                bytes(12), struct.pack("<f", 2.0**exp), cpu.coefficients("tiny", 1)
            )
            v.append(struct.unpack_from("<I", data, 8)[0])
        self.assertEqual(v, [0, 1])

    def test_oracle_rejects_short(self):
        with self.assertRaises(ValueError):
            cpu.update(bytes(11), bytes(4), cpu.coefficients("tiny", 1))
