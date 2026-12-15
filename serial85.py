"""Build CUDA replay from the TT-only branch of the fixed 64-core writer."""

from pathlib import Path

from serial82 import select_tt
from snapshot67 import require, sha

import pages85
import tiled66


def source():
    original = tiled66.source()
    require(sha(original.encode()) == pages85.PIN, "writer pin")
    body = select_tt(original)
    for old, new in (
        ('#include "api/dataflow/dataflow_api.h"', ""),
        ("#define SQ_FN static inline", "#define SQ_FN __device__ __forceinline__"),
        ("static __attribute__((noinline))", "__device__ __noinline__"),
        ("static inline\nState cell", "__device__ __forceinline__\nState cell"),
        ("void kernel_main(){", "__device__ void serial85::Core::kernel_main(){"),
        ("uint32_t*>(buf)", "uint32_t*>(local+buf/4)"),
    ):
        require(body.count(old) == 1, old)
        body = body.replace(old, new)
    adapter = Path(__file__).with_suffix(".cpp").read_text()
    return adapter.replace("SIZES85", ",".join(map(str, pages85.SIZES))) + body


if __name__ == "__main__":
    print(source(), end="")
