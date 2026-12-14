"""A progress marker cannot replace numerical evidence or a successful exit."""

import unittest

from audit_profile import ENV, expected, verify


class ProfileEvidence(unittest.TestCase):
    def setUp(self):
        self.events = expected()
        self.log = [ENV, *self.events, "PASS CHAIN 100", "EXIT 0"]

    def test_prefix(self):
        part = [ENV, *expected(54)]
        self.assertEqual(verify(part, 54, prefix=True)[-1], part[-1])
        for broken in (
            self.log[:-1],
            part,
            self.log + ["EXIT 0"],
            self.log[:-1] + ["EXIT 1"],
            self.log[:-1] + ["Traceback (", "EXIT 0"],
        ):
            with self.assertRaises(ValueError):
                verify(broken)

    def test_corruption(self):
        verify(self.log)
        for name in (
            "EXACT step54.v ",
            "EXACT step54.sqrt ",
            "MATCH 54 ",
            "DIGEST step54 ",
            "CONFIRMED 54 ",
        ):
            idx = next(i for i, row in enumerate(self.log) if row.startswith(name))
            row = self.log[idx]
            for change in (
                [],
                [row, row],
                [" " + row],
                [row[:-1] + ("0" if row[-1] != "0" else "1")],
            ):
                with self.assertRaises(ValueError):
                    verify(self.log[:idx] + change + self.log[idx + 1 :])

    def test_shared_fabrication(self):
        wrong = [row.replace("3e3266f7", "7fc00000") for row in self.log]
        with self.assertRaises(ValueError):
            verify(wrong)
        wrong = [
            row.replace(row.split()[2], "0" * 64)
            if row.startswith("DIGEST step54 ")
            else row
            for row in self.log
        ]
        with self.assertRaises(ValueError):
            verify(wrong)
