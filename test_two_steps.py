import tempfile
import unittest
from pathlib import Path

import torch

from g3_gradient import stack_study
from g3_two_cpu import cases
from two_steps import (
    KEYS,
    N,
    check,
    digest,
    install,
    load_state,
    model_step,
    save_state,
    validate_state,
)


class ResumeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first, cls.second = cases(with_loss=True)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g3.safetensors"
            spans, state = self.first[5:7]
            save_state(path, 1, spans, state)
            with self.assertRaises(FileExistsError):
                save_state(path, 1, spans, state)
            for step, layout in ((2, spans), (1, spans[::-1])):
                with self.assertRaises(ValueError):
                    load_state(path, step, layout)
            restored = load_state(path, 1, spans)
            self.assertEqual(
                digest(*(state[k] for k in KEYS)), digest(*(restored[k] for k in KEYS))
            )
            net, ctx, x = stack_study.build(None)
            install(net[0], spans, restored["w"])
            w, g, layout, loss = model_step(net[0], x, ctx, 2)
            self.assertEqual(layout, spans)
            check("weights", w, self.second[1])
            check("gradient", g, self.second[4])
            check("loss", loss, self.second[7])
            with self.assertRaises(ValueError):
                install(net[0], spans[::-1], restored["w"])

    def test_state_rejections(self):
        state = self.first[6]
        for invalid in (
            {},
            dict(state, extra=state["w"]),
            dict(state, m=state["m"].half()),
            dict(state, v=state["v"][:-1]),
        ):
            with self.assertRaises(ValueError):
                validate_state(invalid)
        for ix, value in ((0, float("inf")), (N, 1.0), (N, -0.0)):
            w = state["w"].clone()
            w[ix] = value
            with self.assertRaises(ValueError):
                validate_state(dict(state, w=w))
        with self.assertRaises(ValueError):
            check("signed zero", torch.tensor(0.0), torch.tensor(-0.0))

    def test_bounds(self):
        for n in (0, 101):
            with self.assertRaises(ValueError):
                next(cases(n))

    def test_audit_rejects_missing_and_duplicate_spans(self):
        from audit_steps import audit

        spans = self.first[5]
        lines = ["RELOADED 50 " + "b" * 64]
        for step in range(51, 101):
            lines.append(f"BEGIN {step}")
            for key in ("w", "m", "v"):
                for name, i, j in spans:
                    lines.append(
                        f"PARAM update{step} {key} {name} {i} {j} {j - i} {j - i}"
                    )
                lines.append(f"FIELD update{step} {key} {N} {N} 21 21 -")
            lines.append(f"MATCH {step} 3f800000 {N} " + "a" * 64)
        lines.append("DONE real steps 50")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "steps.log"
            path.write_text("\n".join(lines))
            self.assertEqual(len(audit(path, True, spans)[1]), 50)
            for bad in (
                lines[:-1],
                lines + [lines[-1]],
                lines[:2] + lines[3:],
                lines[:3] + lines[2:],
                [lines[0].replace("50", "49")] + lines[1:],
            ):
                path.write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    audit(path, True, spans)

    def test_bad_loss_and_digest(self):
        from audit_steps import parse

        spans = self.first[5]
        rows = ["BEGIN 1"]
        for key in KEYS:
            for name, i, j in spans:
                rows.append(f"PARAM update1 {key} {name} {i} {j} {j - i} {j - i}")
            rows.append(f"FIELD update1 {key} {N} {N} 21 21 -")
        for loss, sha in (
            ("7fc00000", "a"),
            ("7f800000", "a"),
            ("bf800000", "a"),
            ("3f800000", "0"),
        ):
            with self.assertRaisesRegex(ValueError, "invalid MSE or digest"):
                parse(rows + [f"MATCH 1 {loss} {N} " + sha * 64], False, spans)

    def test_reject_copied_run_tags_and_errors(self):
        from audit_steps import read_run, sha

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            nonce = "1" * 32
            code = "2" * 64
            digest = "3" * 64
            tag = sha(f"{nonce}/51/{digest}".encode())
            rows = [
                "TTSimTTDevice chip_id=0 PCI",
                f"PROCESS resume {nonce} 101 {code}",
                "SECOND_MOMENT refined",
                f"MATCH 51 3f800000 {N} {digest}",
                "RUN_STEP 51 " + tag,
                "DONE real steps 50",
                "Cluster destructor completed",
            ]

            def read(lines):
                data = "\n".join(lines).encode()
                (base / "resume.raw").write_bytes(data)
                return read_run(
                    base, "resume", f"resume {nonce} {code} 0 {sha(data)}", code
                )

            self.assertEqual(read(rows)[0], (nonce, "101"))
            for i, value in (
                (0, "unknown"),
                (1, rows[1].replace(nonce, "4" * 32)),
                (2, "SECOND_MOMENT simple"),
                (4, "RUN_STEP 51 " + sha(f"{'4' * 32}/51/{digest}".encode())),
                (6, "Traceback"),
                (6, " DONE forged"),
            ):
                with self.assertRaises(ValueError):
                    read(rows[:i] + [value] + rows[i + 1 :])
