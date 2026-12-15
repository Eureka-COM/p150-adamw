"""Only file, launch schedule and event validation. No tensor execution."""

import unittest

from adam52 import coefficients, pages, source
from audit52 import HERE, SOURCE, digest, events


class Shared(unittest.TestCase):
    def test_shared(self):
        self.assertEqual(digest(source().encode()), SOURCE)
        regions = list(pages())
        self.assertEqual(len({(x, y) for x, y, _ in regions}), 49)
        self.assertEqual(
            sorted(t for _, _, p in regions for t in range(p, p + 4)), list(range(196))
        )

    def test_steps(self):
        for n in (0, -1, 101, True, 1.0, "1"):
            with self.assertRaises(ValueError):
                coefficients(n)
        self.assertEqual(len({coefficients(n) for n in range(1, 101)}), 100)

    def test_log(self):
        lines = (HERE / "train52.log").read_text().splitlines()
        self.assertEqual(len(events(lines)), 100)
        for prefix in (
            "INTEGER 71 ",
            "STEP 1 ",
            "INTEGER_PASS ",
            "EXIT ",
            "BOUNDARY ",
            "CONTROL_PASS ",
            "CHECK 32 ",
            "SHARED ",
            "MONITOR ",
        ):
            i = next(i for i, v in enumerate(lines) if v.startswith(prefix))
            for changed in ([], [lines[i], lines[i]], [" " + lines[i]], ["Traceback"]):
                with (
                    self.subTest(prefix=prefix, changed=changed),
                    self.assertRaises(ValueError),
                ):
                    events(lines[:i] + changed + lines[i + 1 :])
