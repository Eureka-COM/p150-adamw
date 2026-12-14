"""Exercise the run auditor against mutations in disposable copies of a valid pair."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_steps import sha, verify


def challenge(source):
    verify(source)
    files = {
        name: (source / name).read_bytes()
        for name in ("runner.log", "step50.safetensors", "checkpoint.raw", "resume.raw")
    }
    orig = files["resume.raw"].decode()
    master = files["checkpoint.raw"].decode()
    suffix = master[master.index("BEGIN 51\n") : master.index("DONE real steps 100")]
    record = orig[orig.index("MATCH 51 ") :].splitlines()[0]
    cases = {
        "copied_suffix": orig[: orig.index("BEGIN 51\n")]
        + suffix
        + orig[orig.index("DONE real steps 50") :],
        "wrong_mode": orig.replace("SECOND_MOMENT refined", "SECOND_MOMENT simple"),
        "extra": orig.replace("BEGIN 51\n", "BEGIN 51\n UNEXPECTED\n"),
        "hidden_match": orig + " MATCH 42\n",
        "runtime_error": orig + "Traceback (most recent call last):\n",
        "missing_parameter": orig.replace(
            next(x for x in orig.splitlines() if x.startswith("PARAM ")) + "\n", "", 1
        ),
        "duplicate_match": orig.replace(record, record + "\n" + record),
        "changed_step": orig.replace("BEGIN 51\n", "BEGIN 52\n"),
        "invalid_loss": orig.replace(
            record, record.replace(record.split()[2], "7fc00000")
        ),
        "changed_digest": orig.replace(
            record, record.replace(record.split()[-1], "0" * 64)
        ),
    }
    with TemporaryDirectory(dir=source.parent) as tmp:
        folder = Path(tmp)

        def reject(name, changed):
            for file, data in (files | changed).items():
                (folder / file).write_bytes(data)
            try:
                verify(folder)
            except ValueError as e:
                print("REJECT", name, str(e)[:96])
            else:
                raise ValueError("unexpected acceptance: " + name)

        for name, text in cases.items():
            if text == orig:
                raise ValueError(name)
            # Update the outer file digest too, so the event checks are exercised.
            receipt = files["runner.log"].replace(
                sha(orig.encode()).encode(), sha(text.encode()).encode()
            )
            reject(name, {"resume.raw": text.encode(), "runner.log": receipt})
        reject(
            "exit_code", {"runner.log": files["runner.log"].replace(b" 0 ", b" 1 ", 1)}
        )
        reject("wrong_hash", {"resume.raw": files["resume.raw"] + b"\n"})
        state = bytearray(files["step50.safetensors"])
        state[-1] ^= 1
        reject("changed_checkpoint", {"step50.safetensors": bytes(state)})
    print("PASS rejected", len(cases) + 3, "mutations")


if __name__ == "__main__":
    challenge(Path(sys.argv[1]))
