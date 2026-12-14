import unittest

from audit_window import events


class TestWindowAudit(unittest.TestCase):
    def test_provenance(self):
        kf = "f" * 64
        lines = [
            "TARGET 1chip [0]",
            "BEGIN LINKED 86",
            "DOT scan.forward 32 32",
            "WINDOW FORWARD " + kf,
            "DOT scan.du 32 32",
            "DOT scan.da 32 32",
            "FF dlog 768 768 -",
            "WINDOW REVERSE",
            "DONE LINKED 86",
            "EXIT 0",
        ]
        events(lines, 86, kf)
        for i in range(len(lines)):
            for corrupt in (
                lines[:i] + lines[i + 1 :],
                lines[:i] + [lines[i]] + lines[i:],
            ):
                with self.assertRaises(ValueError):
                    events(corrupt, 86, kf)
        for value in ("Traceback (", " EXIT 1", " WINDOW REVERSE"):
            with self.assertRaises(ValueError):
                events([value] + lines, 86, kf)
        with self.assertRaises(ValueError):
            events(lines, 86, "0" * 64)
