import unittest

from audit_shift import markers, verify_events


class ShiftAudit(unittest.TestCase):
    def test_missing_stages(self):
        records = ["TARGET 1chip [0]"] + markers(7)
        verify_events(records, 7)
        for i in range(len(records)):
            for changes in ([], [records[i], records[i]], [" " + records[i]]):
                with self.assertRaises(ValueError):
                    verify_events(records[:i] + changes + records[i + 1 :], 7)

    def test_final(self):
        records = ["TARGET 1chip [0]"] + [
            line for i in range(7, 11) for line in markers(i)
        ]
        verify_events(records + ["EXIT 0"], 10)
        for end in ([], ["EXIT 1"], ["EXIT 0", "EXIT 0"], ["Traceback (", "EXIT 0"]):
            with self.assertRaises(ValueError):
                verify_events(records + end, 10)

    def test_restart_after_ten(self):
        records = ["TARGET 1chip [0]"] + [
            line for i in range(11, 21) for line in markers(i)
        ]
        verify_events(records + ["EXIT 0"], 20, first=11)
        verify_events(["TARGET 1chip [0]"] + markers(11), 11, first=11)
        for end, first, items in [
            (20, 11, records),
            (20, 7, records + ["EXIT 0"]),
            (10, 11, records),
            (11, 11, ["TARGET 1chip [0]"] + markers(11) + ["EXIT 0"]),
            (20, 11, records[0:1] + markers(10) + records[1:] + ["EXIT 0"]),
        ]:
            with self.assertRaises(ValueError):
                verify_events(items, end, first=first)
