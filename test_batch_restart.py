from pathlib import Path
import tempfile
import unittest
import torch
from safetensors.torch import load_file
from batch_restart import inputs, restore, run, setup


class Restart(unittest.TestCase):
    def test_resume_and_bad_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            run("cpu", path, "full")
            run("cpu", path, "resume")
            saved = load_file(path / "batch-2.safetensors")
            for key in ("next_batch", "bias.step", "weight.exp_avg"):
                with self.assertRaises(ValueError):
                    restore(*setup("cpu"), {**saved, key: torch.tensor(1)})
            del saved["bias.exp_avg_sq"]
            with self.assertRaises(KeyError):
                restore(*setup("cpu"), saved)

    def test_distinct(self):
        samples = inputs()
        for i, (x, y) in enumerate(samples):
            for z, w in samples[:i]:
                self.assertFalse(torch.equal(x, z))
                self.assertFalse(torch.equal(y, w))
