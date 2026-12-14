import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from cpu_case import inputs, run
from safetensors.torch import load_file, save_file


class AdamRestart(unittest.TestCase):
    def test_two_plus_two(self):
        x = inputs()
        full = run(x)
        self.assertEqual(len(full), 16)
        state = {k: v for k, v in run(x, stop=2).items() if k.startswith("2.")}
        with tempfile.TemporaryDirectory() as d:
            save_file(x, d + "/input")
            save_file(state, d + "/resume")
            code = """from cpu_case import run
from safetensors.torch import load_file,save_file
import sys
d = sys.argv[1]
save_file(run(load_file(d+'/input'),load_file(d+'/resume')),d+'/out')"""
            subprocess.run(
                [sys.executable, "-B", "-c", code, d],
                cwd=Path(__file__).parent,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                check=True,
            )
            got = load_file(d + "/out")
            self.assertEqual(len(got), 8)
            for k, v in got.items():
                self.assertTrue(torch.equal(full[k], v))
        for key in state:
            with self.assertRaises(ValueError):
                run(x, {k: v for k, v in state.items() if k != key})
        with self.assertRaises(ValueError):
            run(x, {**state, "2.step": torch.tensor(3.0)})
