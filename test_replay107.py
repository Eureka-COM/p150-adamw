"""Falsifiers for input, module, step and resume claims. No device required."""

import csv
import json
import struct
import unittest
from pathlib import Path
from unittest.mock import patch

from snapshot67 import sha

import audit107 as a
import integer106 as fp
import limits107
import readback107
import resume107

HERE = Path(__file__).resolve().parent


class Evidence(unittest.TestCase):
    def test_duplicate_module(self):
        line = f"{sha(b'file')}  p150-pytorch/train67.py\n".encode()
        self.assertEqual(len(a.manifest(line)), 1)
        with self.assertRaises(ValueError):
            a.manifest(line + line)

    def test_before_after_actual(self):
        line = f"{sha(b'a')}  train.py\n".encode()
        other = f"{sha(b'b')}  train.py\n".encode()
        worker = f"{sha(b'c')}  worker/replay.py\n".encode()
        with patch.object(a, "MAIN", sha(line)):
            valid = a.provenance(
                line, line, line + worker, {"replay.py": sha(b"c")}, {"train.py"}
            )
            self.assertEqual(len(valid), 2)
            for after, loaded in [
                (other, line),
                (line, other),
                (line, b""),
                (line, line + worker),
            ]:
                with self.assertRaises(ValueError):
                    a.provenance(line, after, loaded, {}, {"train.py"})

    def test_required_source(self):
        required = {
            "p150-pytorch/train67.py",
            "p150-pytorch/train66.py",
            "p150-pytorch/fresh100.py",
            "model/bh_mosaic/models/mosaic_block_tt.py",
        }
        self.assertTrue(required <= a.MODEL)

    def test_untrusted_path(self):
        for k in ("../test.py", "/tmp/test.py", "a/../../b"):
            with self.assertRaises(ValueError):
                a.manifest(f"{sha(b'file')}  {k}\n".encode())

    def test_negative_zero(self):
        with self.assertRaisesRegex(ValueError, "transfer"):
            readback107.check("w", struct.pack("<f", -0.0), bytes(4))

    def test_readback_single_bit(self):
        data = bytes(8192 * 4)
        for pos in (0, 3, len(data) - 1):
            bad = bytearray(data)
            bad[pos] ^= 1
            with self.assertRaises(ValueError):
                readback107.check("input", bad, data)

    def test_handoff_changed(self):
        state = bytes(3 * a.SIZE)
        full = bytes(a.audit99.TOTAL)
        with patch.object(readback107, "WARM", sha(state)):
            a.check_handoff(full, state)
            for i in (0, a.SIZE, 2 * a.SIZE, len(state) - 1):
                bad = bytearray(state)
                bad[i] = 1
                with self.assertRaises(ValueError):
                    a.check_handoff(full, bad)

    def test_both_states_substituted(self):
        with self.assertRaisesRegex(ValueError, "handoff"):
            a.check_handoff(bytes(a.audit99.TOTAL), bytes(3 * a.SIZE))

    def test_snapshot_mismatch(self):
        good = struct.pack("<I", 50) + bytes(12288)
        with patch.object(resume107, "SNAP", sha(good)):
            self.assertEqual(resume107.restore(good), [bytes(4096)] * 3)
            for p in (0, 4, 4100, 8196, len(good) - 1):
                bad = bytearray(good)
                bad[p] ^= 1
                with self.assertRaises(ValueError):
                    resume107.restore(bad)

    def test_limit_predictions(self):
        for key, moment in zip(
            limits107.KEYS,
            (fp.NAN, fp.INF | fp.SIGN, fp.INF | fp.SIGN, fp.INF, fp.NAN),
            strict=True,
        ):
            state = [
                struct.unpack_from("<I", data)[0]
                for data in limits107.vector(0, key, 0)
            ]
            g = struct.unpack_from("<I", limits107.vector(0, key, 1))[0]
            lr, a1, a2, eps, wd = limits107.config(key)
            w, m, v = fp.step(*state, g, fp.constants(a1, a2, 1, lr, eps, wd), True)
            self.assertEqual(
                (w, m, v), (fp.NAN, moment, 0 if key == "undefined" else fp.INF)
            )

    def test_published_tables(self):
        text = (HERE / "audit107.log").read_text()
        for filename in ("transfers107.tsv", "modules107.tsv"):
            buf = (HERE / filename).read_bytes()
            rows = list(csv.DictReader(buf.decode().splitlines(), delimiter="\t"))
            self.assertIn(f"PASS {filename} {len(rows)} {sha(buf)}", text.splitlines())
            if filename == "modules107.tsv":
                self.assertTrue(
                    a.MODEL <= {r["module"] for r in rows if r["role"] == "gpu"}
                )
            else:
                self.assertEqual(len(rows), 130)
                for step in ("1", "2"):
                    data = [r for r in rows if r["step"] == step]
                    self.assertEqual(len({r["name"] for r in data}), 65)
                    self.assertEqual(sum(int(r["words"]) for r in data), 616312)
        pins = json.loads((HERE / "proof107.json").read_text())
        self.assertEqual(len(pins), 6)
