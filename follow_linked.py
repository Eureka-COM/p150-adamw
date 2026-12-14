"""Independent read-only audit of a growing run_linked.sh directory."""

import argparse
import time
from pathlib import Path

import torch

from audit_linked_chain import audit
from audit_live import check, filtered


def progress(text):
    # Only consume newline-terminated records. A concurrent append may be partial.
    rows = [
        line.split(" ", 1)[1]
        for line in text.splitlines(keepends=True)
        if line.endswith("\n")
    ]
    complete = [int(line.split()[1]) for line in filtered(rows, "COMPLETE ")]
    check(complete == list(range(5, 5 + len(complete))), "out-of-order completion")
    end = 4 + len(complete)
    check(end <= 100, "range")
    return end, filtered(rows, ("EXIT ", "FAILED ", "PAUSED ", "POSSIBLE STALL "))


def follow(folder, previous):
    audited = 4
    observed = 0
    while True:
        end, events = progress((folder / "progress.log").read_text())
        if end > audited:
            audit(folder, previous, end)
            audited = end
            print("VERIFIED THROUGH", audited, flush=True)
        for event in events[observed:]:
            print("OBSERVED", event.strip(), flush=True)
            if event.startswith("FAILED "):
                raise RuntimeError(event)
            if event.startswith("EXIT "):
                check(event.strip() == "EXIT 0", "producer error")
                check(
                    audited == 100 or bool(filtered(events, "PAUSED BEFORE ")),
                    "early exit",
                )
                return
        observed = len(events)
        time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    follow(args.folder, args.previous)
