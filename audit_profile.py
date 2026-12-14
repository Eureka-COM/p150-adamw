"""Offline check of the exact event sequence and the independently pinned roots."""

import argparse
from pathlib import Path

from audit_live import HERE, check, sha

ROOTS = "f4a7ba63bfa314d9331020480a5f978f636dc9c06f2edde11307867751a959b4"
CPU = "8a9e98431687721f48f8fabbfb62c75eb7c6d5c7e8722e29063cc75acf03ba35"
TARGET = "TARGET 1chip [0]"
ENV = "PASS environment 1chip {'torch': '2.11.0+cpu', 'safetensors': '0.8.0'}"


def expected(count=100):
    check(1 <= count <= 100, "count")
    path = HERE / "roots27.log"
    source = HERE / "cpu22.log"
    check(sha(path) == ROOTS and sha(source) == CPU, "reference files")
    records = path.read_text().splitlines()
    pairs = source.read_text().splitlines()
    check(len(records) == 102 and len(pairs) == 200, "inventory")
    events = [TARGET]
    fields = ["w", "m", "v", "sqrt"]
    for j in range(count + 2):
        n = j - 1
        label = f"first{j + 1}" if j < 2 else f"step{n}"
        _, name, _, root, state = records[j].split()
        check(name == label, "root index")
        events.append(f"FIRST {j + 1}" if j < 2 else f"UPDATE {n}")
        events.extend(f"EXACT {label}.{k} 199976 199976 -" for k in fields)
        events.append(f"DIGEST {label} {root} {state}")
        if j == 1:
            events.append("PASS FIRST 2")
        if n > 0:
            match, mark = pairs[2 * n - 2 : 2 * n]
            check(mark == f"STATE {n} {state}", name)
            if n > 1:
                events.append(match)
            events.append(f"CONFIRMED {n} {state}")
    return events


def verify(lines, count=100, *, prefix=False):
    events = expected(count)
    check(lines.count(TARGET) == 1 and lines.count(ENV) == 1, "target or versions")
    start = lines.index(TARGET)
    check(lines.index(ENV) < start, "environment order")
    check(
        not any(
            any(
                tag in row
                for tag in ("Traceback (", " ERROR:", "signal 15:", "TT_FATAL")
            )
            for row in lines
        ),
        "execution failed",
    )
    tags = (
        "FIRST ",
        "EXACT ",
        "DIGEST ",
        "UPDATE ",
        "CONFIRMED ",
        "MATCH ",
        "EXIT ",
        "PASS FIRST ",
        "PASS CHAIN ",
        "TARGET ",
    )
    check(
        not any(row.lstrip().startswith(tags) for row in lines[:start]), "orphan event"
    )
    if prefix:
        check(count < 100, "use full audit")
        end = len(lines)
    else:
        check(count == 100 and lines[-1:] == ["EXIT 0"], "exit status")
        events.append("PASS CHAIN 100")
        end = start + len(events)
        check(
            not any(row.lstrip().startswith(tags) for row in lines[end:-1]),
            "trailing event",
        )
    observed = lines[start:end]
    check(len(observed) == len(events), "event count")
    for i, (row, target) in enumerate(zip(observed, events, strict=True)):
        check(row == target, f"event {i + 1}: expected {target}")
    return events


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--prefix", type=int, choices=range(1, 100))
    args = p.parse_args()
    data = args.path.read_text().splitlines()
    rows = verify(data, args.prefix or 100, prefix=args.prefix is not None)
    print(
        "PREFIX" if args.prefix else "FINAL",
        args.prefix or 100,
        len(rows),
        sha(args.path),
    )
