"""Corrupt physical tiles, update constants, parameter slots and simulator records."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import audit85
import device85
import pages85 as spec
import serial85
import tiled66


class AdamWriter(unittest.TestCase):
    def test_writer(self):
        source = serial85.source()
        self.assertIn("<<<64,1,0,stream>>>", source)
        self.assertIn("for(unsigned i=0; i<1024; ++i)", source)
        self.assertNotIn("apply66", source)
        with (
            patch.object(tiled66, "source", return_value=source),
            self.assertRaisesRegex(ValueError, "pin"),
        ):
            serial85.source()

    def test_workers(self):
        lines = Path(__file__).with_name("slots85.log").read_text().splitlines()
        cores, configs = spec.capture(lines)
        self.assertEqual((len(cores), len(configs), len(set(configs))), (64, 101, 100))
        for idx in (1, 64, 65, 66, 165):
            for j in range(2, len(lines[idx].split())):
                changed = lines.copy()
                args = changed[idx].split()
                args[j] = str(int(args[j]) ^ 1)
                changed[idx] = " ".join(args)
                with self.assertRaises(ValueError):
                    spec.capture(changed)
        for bad in (lines[:-1], lines + lines[-1:], lines[:4] + lines[3:]):
            with self.assertRaises(ValueError):
                spec.capture(bad)

    def test_pages(self):
        from collections import Counter
        from struct import iter_unpack

        counts = Counter(v >> 28 for (v,) in iter_unpack("<I", spec.events()) if v)
        self.assertEqual(counts, {1: 904, 2: 678, 3: 226, 4: 226})

    def test_tiling(self):
        # Five length-four vectors precede the 136x128 first key projection.
        raw = bytearray(spec.SIZE)
        positions = [
            (0, 0),
            (3, 3),
            (4, 1024),
            (20 + 16, 5 * 1024 + 256),
            (20 + 128 * 16, 5 * 1024 + 512),
            (20 + 128 * 32, 9 * 1024),
            (20 + 128 * 135 + 127, 24 * 1024 + 256 + 7 * 16 + 15),
        ]
        for i, (src, _) in enumerate(positions, 1):
            raw[src * 4] = i
        result = audit85.packed(raw)
        self.assertEqual(sum(result), sum(range(1, len(positions) + 1)))
        for i, (_, dst) in enumerate(positions, 1):
            self.assertEqual(result[dst * 4], i)

    def test_padding_and_sign(self):
        ref = {k: bytes(spec.SIZE) for k in audit85.FIELDS}
        raw = bytearray(3 * spec.BANK)
        audit85.compare(raw, ref, 0)
        for i, key in enumerate(audit85.FIELDS):
            for word in (0, 4):
                j = i * spec.BANK + 4 * word + 3
                raw[j] = 128
                with self.assertRaisesRegex(ValueError, key + " physical"):
                    audit85.compare(raw, ref, 0)
                raw[j] = 0

    def test_record_guard(self):
        env = {
            "TT_METAL_ARCH_NAME": "blackhole",
            "CUDA_VISIBLE_DEVICES": "",
            "TT_METAL_SIMULATOR": "/test/libttsim_bh.so",
            "TT_METAL_SLOW_DISPATCH_MODE": "1",
        }
        device85.validate("record", env)
        for key in (
            *env.keys(),
            "TT_METAL_MOCK_CLUSTER_DESC_PATH",
            "TT_METAL_NULL_KERNELS",
            "TT_METAL_EMULE_MODE",
        ):
            with self.assertRaises(ValueError):
                device85.validate("record", env | {key: "wrong"})
        for k in (-1, 101, False):
            with self.assertRaises(ValueError):
                device85.selected(k)

    def test_separate_record(self):
        ref = {k: bytes([j]) * spec.SIZE for j, k in enumerate(audit85.FIELDS)}
        with (
            TemporaryDirectory() as d,
            patch.object(
                audit85,
                "references",
                return_value=iter([("isolated", 1, "", ref)] * 2),
            ),
        ):
            dest = Path(d)
            path = dest / "isolated-1.bin"
            raw = bytearray(b"".join(ref.values()))
            path.write_bytes(raw)
            with patch("builtins.print"):
                device85.compare(None, dest, 0)
            raw[-1] ^= 1
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "v first difference 199975"):
                device85.compare(None, dest, 0)
            with self.assertRaisesRegex(ValueError, "files"):
                device85.compare(None, dest, 1)
