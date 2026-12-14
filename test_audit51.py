"""Test the trajectory reader with synthetic bytes, no model or accelerator."""

import json
import math
import unittest

from audit51 import HERE, ROW, SHAPES, digest, ranges, segment


class Records(unittest.TestCase):
    def test_ranges(self):
        lines = (HERE / "sqrt51.log").read_text().splitlines()
        ranges(lines)
        i = next(i for i, line in enumerate(lines) if line.startswith("RANGE "))
        for changed in (
            lines[:i] + lines[i + 1 :],
            lines + [lines[i]],
            lines[:i] + [lines[i + 1], lines[i]] + lines[i + 2 :],
        ):
            with self.assertRaises(ValueError):
                ranges(changed)

    def test_bytes(self):
        data = bytes(ROW)
        offsets = {}
        size = 0
        hashes = ["STATE", "2"]
        for k, shape in SHAPES.items():
            stop = size + 4 * math.prod(shape)
            offsets[k] = {"dtype": "F32", "shape": shape, "data_offsets": [size, stop]}
            if k in ("g", "w", "m", "v"):
                hashes.append(digest(data[size:stop]))
            size = stop
        head = json.dumps(offsets).encode()
        ref = len(head).to_bytes(8, "little") + head + data
        state = " ".join(hashes)
        segment(data, ref, state, 2)
        for k in offsets:
            i, j = offsets[k]["data_offsets"]
            for bit in (i + 3, j - 1):
                modified = bytearray(data)
                modified[bit] = 128
                with self.subTest(field=k, byte=bit), self.assertRaises(ValueError):
                    segment(modified, ref, state, 2)
        for short in (data[:-1], data + b"\0"):
            with self.assertRaises(ValueError):
                segment(short, ref, state, 2)
        for stamp in (state.replace("STATE 2", "STATE 3"), state[:-1]):
            with self.assertRaises(ValueError):
                segment(data, ref, stamp, 2)
