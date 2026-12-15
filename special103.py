"""Opt-in exceptional FP32 arithmetic for the tiled AdamW writer.

Keep the original finite-only source pinned so previous captures remain replayable.
The NaN encoding follows the observed CUDA arithmetic on the target build.
"""

from snapshot67 import require, sha

import tiled66
from pages85 import PIN

MAC = """
    const uint32_t ax=x & mag, ay=y & mag, az=z & mag;
    if (ax > inf || ay > inf || az > inf) return invalid;
    if (ax == inf || ay == inf) {
        if (ax == 0 || ay == 0) return invalid;
        const uint32_t product_sign = (x ^ y) & sign;
        if (az == inf && (z & sign) != product_sign) return invalid;
        return product_sign | inf;
    }
    if (az == inf) return z;
"""

DIV = """
    const uint32_t ax=x & mag, ay=y & mag;
    if (ax > inf || ay > inf || (ax == inf && ay == inf) ||
        (ax == 0 && ay == 0)) return invalid;
    if (ax == inf || ay == 0) return ((x ^ y) & sign) | inf;
    if (ay == inf) return (x ^ y) & sign;
"""


def source():
    code = tiled66.source()
    require(sha(code.encode()) == PIN, "base writer")
    for old, new in (
        (
            "// Division by zero and nonfinite operands are rejected by a NaN sentinel.",
            "// Variant 103 handles nonfinite operands and canonicalizes NaNs.",
        ),
        (
            "constexpr uint32_t invalid = 0x7fc00000u;",
            "constexpr uint32_t invalid = 0x7fffffffu;",
        ),
        (
            "if ((x & mag) >= inf || (y & mag) >= inf || (z & mag) >= inf) return invalid;",
            MAC,
        ),
        (
            "if ((x & mag) >= inf || (y & mag) >= inf || !(y & mag)) return invalid;",
            DIV,
        ),
    ):
        require(code.count(old) == 1, "source guard")
        code = code.replace(old, new)
    return code
