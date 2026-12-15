"""Check TT arguments and every data-movement event for the 21 G3 parameters."""

from struct import pack, unpack

from block65 import PARAMS
from snapshot67 import require, sha

PIN = "ee0b7447a7dfeea59e481506527f83b681f96c80a7159ab4079d9970f1d484c8"
INPUT = "4ad724e3bac6a58ad1adb3112d0314402ffcd7cc9b3847b3939253050471c41d"
GRAD = "dbef0c6c84ffc3703cd412d4b2cd937065b1f032fa13eea060d6a0d58a6f1ac9"
TT = "18fa9de33261db6f9ebada83d337895189593db68884ff2ebebd6f4e03d2896e"
N = 199976
PAGES = 226
SIZE = 4 * N
BANK = PAGES * 4096
SHAPES = tuple(shape[-2:] for _, _, shape in PARAMS.values())
SIZES = tuple(((h + 31) // 32) * ((w + 31) // 32) for h, w in SHAPES)
CASES = [("isolated", 1)] + [("chain", i) for i in range(1, 101)]


def workers():
    rows = []
    for i, ((h, w), size) in enumerate(zip(SHAPES, SIZES, strict=True)):
        slots = (i, i + 21, i + 42, i + 63, i + 85, i + 106, i + 127, 84)
        for start in range(0, size, 4):
            rows.append((*slots, start, min(size, start + 4), h, w))
    require(
        len(rows) == 64 and sum(SIZES) == PAGES and sum(h * w for h, w in SHAPES) == N,
        "layout",
    )
    return rows


def capture(lines):
    require(
        len(lines) == 168
        and lines[0] == "WRITER " + PIN
        and lines[-2:] == ["PASS mock only 101 6464 22826", "EXIT 0"],
        "mock",
    )
    cores = []
    for i, expected in enumerate(workers()):
        fields = lines[i + 1].split()
        row = tuple(map(int, fields[2:]))
        require(fields[:2] == ["CORE", str(i)] and row == expected, "worker")
        cores.append(row)
    configs = []
    for (case, n), line in zip(CASES, lines[65:-2], strict=True):
        fields = line.split()
        values = tuple(map(int, fields[3:]))
        expected = pack(
            "<7f",
            0.1,
            0.01,
            0.99,
            (1 - 0.99**n) ** -0.5,
            1e-6,
            0.999995,
            -0.0005 / (1 - 0.9**n),
        )
        require(
            fields[:3] == ["CONFIG", case, str(n)]
            and values == unpack("<7I", expected),
            "step constants",
        )
        configs.append(values)
    return cores, configs


def events():
    data = bytearray()
    for row in workers():
        ops = []
        for page in range(row[8], row[9]):
            for start, count, tag in ((0, 4, 1), (4, 3, 2)):
                for j in range(count):
                    ops.append((tag << 28) + (row[start + j] << 16) + (page << 8) + j)
                ops.append((tag + 2) << 28)
        data.extend(pack("<40I", *ops, *([0] * (40 - len(ops)))))
    return bytes(data)


def inputs(path, isolated):
    data = path.read_bytes()
    grad = isolated.read_bytes()
    require(
        len(data) == SIZE * 101
        and sha(data) == INPUT
        and len(grad) == SIZE
        and sha(grad) == GRAD,
        "fixed inputs",
    )
    return memoryview(data), grad
