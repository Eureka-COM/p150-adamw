import unittest

from audit_live import HERE, filtered
from audit_mesh import BATCHES, WORDS, validate


class AuditMesh(unittest.TestCase):
    def test_coverage(self):
        rows = filtered((HERE / "series16.log").read_text().splitlines(), "MATCH ")[
            :100
        ]
        rows.append("TARGET test [0, 2, 3, 1]")
        for batch in BATCHES:
            rows.append("INPUT " + " ".join(map(str, batch)) + " " + "a" * 64)
            for name, count in WORDS.items():
                for rank, n in enumerate(batch):
                    rows.append(f"EXACT mesh.{n}.{rank}.{name} {count} {count} -")
                rows.append(f"OUTPUT {name} " + "b" * 64)
        rows.append("DONE MESH test")
        self.assertEqual(len(validate(rows, "test")), 12)
        for idx in (0, 100, 101, 102, 106, len(rows) - 1):
            for altered in (
                rows[:idx] + rows[idx + 1 :],
                rows[:idx] + [rows[idx]] + rows[idx:],
            ):
                with self.assertRaises(ValueError):
                    validate(altered, "test")
        for bad in (
            "EXACT mesh.1.1.prob 32768 32768 -",
            "EXACT mesh.1.0.prob 32767 32768 -",
        ):
            with self.assertRaises(ValueError):
                validate(rows[:102] + [bad] + rows[103:], "test")
