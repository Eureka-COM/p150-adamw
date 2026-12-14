"""Synthetic log structure only. No numerical or device simulation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from envelope47 import validate


class Receipts(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.pin = "a" * 64
        self.events = ["INPUT " + self.pin]
        self.raw = []
        for n in range(1, 101):
            self.events.append(f"STEP {n} {n:064x} {n + 200:064x}")
            self.raw.append(f"SAVED {n} {n + 200:064x}")
        self.events.append("DONE 100")
        self.write("exit.txt", ["0"])
        self.write("tee.txt", ["0"])
        self.write("events.txt", self.events)
        self.write("raw.log", self.raw)

    def write(self, name, lines):
        (self.path / name).write_text("\n".join(lines) + "\n")

    def test_complete(self):
        self.assertEqual(validate(self.path, self.pin), self.events)

    def test_wrong_archive(self):
        with self.assertRaises(ValueError):
            validate(self.path, "b" * 64)

    def test_bad_exit_or_write(self):
        for name in ("exit.txt", "tee.txt"):
            with self.subTest(name=name):
                self.write(name, ["1"])
                with self.assertRaises(ValueError):
                    validate(self.path, self.pin)
                self.write(name, ["0"])

    def test_event_corruption(self):
        for i, bad in enumerate(
            (
                self.events[:-1],
                self.events + [self.events[-1]],
                self.events[:50] + self.events[51:],
                [*self.events[:50], self.events[49], *self.events[51:]],
                [*self.events[:50], self.events[50][:-1] + "Z", *self.events[51:]],
            )
        ):
            with self.subTest(case=i):
                self.write("events.txt", bad)
                with self.assertRaises(ValueError):
                    validate(self.path, self.pin)

    def test_log_corruption(self):
        for i, bad in enumerate(
            (
                self.raw[:-1],
                self.raw + [self.raw[-1]],
                [" " + self.raw[0], *self.raw[1:]],
                [self.raw[0][:-1] + "0", *self.raw[1:]],
                self.raw + ["KeyboardInterrupt"],
                self.raw + ["Traceback (most recent call last):"],
            )
        ):
            with self.subTest(case=i):
                self.write("raw.log", bad)
                with self.assertRaises(ValueError):
                    validate(self.path, self.pin)
