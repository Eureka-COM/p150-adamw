"""Recheck the retained 102 and 103 captures directly, without their table generators."""

import hashlib
import struct
import sys
from pathlib import Path

ZERO = "c65eec34c14e753a196a4aef17440f9ba3e30f715098adb9c9d952de5e424aa4"
BATCH = "e2f881b2d46b7aa5cd10a1b5862ba1f40516ed526d714d2418ab07684d71c5e2"
RESTART = "4696f43443859a63b552cba838982b4fe0fb0a50cc1b0a64a862dbbb33206d53"
KEYS = (
    ["negzero", "none", "tiny", "large", "overflow", "nan", "infinity", "cancel", "sparse", "lr", "beta", "eps", "wd"]
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify_launch(job):
    lines = (job / "launch.log").read_text().splitlines()
    check(lines[-1] == "EXIT 0", "launch")
    count = 0
    for line in lines:
        h, sep, name = line.partition("  ")
        if len(h) == 64 and sep and not name.startswith("/"):
            check(
                ".." not in Path(name).parts and digest((job / name).read_bytes()) == h,
                name,
            )
            count += 1
    return count


def read(d, name):
    return (d / d.name.split("-")[1] / (name + ".bin")).read_bytes()


def old_diff(edge, old):
    pos = bits = words = 0
    for n in range(1, 5):
        for key in KEYS:
            size = 65536 if key == "sparse" else 4096
            for field in "wmv":
                delta = []
                for offset in range(pos, pos + size, 4):
                    x = struct.unpack_from("<I", edge, offset)[0]
                    y = struct.unpack_from("<I", old, offset)[0]
                    if x != y:
                        delta.append((offset - pos) // 4)
                        bits += (x ^ y).bit_count()
                        words += 1
                pos += size
                expected = []
                if n >= 2 and key in ("nan", "infinity"):
                    expected = [j for j in range(1024) if j % 3 != 2]
                elif n >= 2 and key == "overflow" and field != "m":
                    expected = [j for j in range(1024) if j % 4 != 3]
                check(delta == expected, (n, key, field))
    check(
        pos == len(edge) == len(old) and (words, bits) == (16902, 240749),
        "negative control",
    )
    return words, bits


def run(zero, group):
    a, b = sorted(zero.glob("zero102-*-*"))
    c, o, e = sorted([*group.glob("batch103-*-*"), *group.glob("ext103-*-*")])
    total = sum(verify_launch(d) for d in (a, b, c, o, e))
    check(total == 38, "local hashes")
    data = b"".join(read(a, str(i)) for i in range(1, 5))
    check(
        data == b"".join(read(b, str(i)) for i in range(1, 5))
        and len(data) == 9598848
        and digest(data) == ZERO,
        "zero",
    )
    print("102", len(data) // 4, digest(data))
    edge, chain = read(c, "edge"), read(c, "chain")
    check(
        len(edge) == 1376256
        and len(chain) == 1228800
        and digest(edge + chain) == BATCH,
        "reference",
    )
    check(read(e, "edge") == edge, "extended")
    tail = chain[50 * 12288 :]
    check(digest(tail) == RESTART, "tail")
    for d in (o, e):
        check(read(d, "chain") == chain, "chain")
        check(
            read(d, "step50") == struct.pack("<I", 50) + chain[49 * 12288 : 50 * 12288],
            "snapshot",
        )
        check(read(d, "resume") == tail, "resume")
    print("103", len(edge + chain) // 4, digest(edge + chain))
    print("RESUME", len(tail) // 4, digest(tail))
    print("OLD_DIFF", *old_diff(edge, read(o, "edge")))
    print("PASS", total, "hashes")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
