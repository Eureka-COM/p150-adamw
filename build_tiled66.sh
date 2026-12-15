#!/bin/bash
# Compile a single Blackhole BRISC translation unit without opening a device.
set -euo pipefail
src=$(realpath "$(dirname "$0")/tiled66.cpp")
metal=${TT_METAL_HOME:-$HOME/blackhole-p150/tt-metal}
prefix=${SFPI_HOME:-/opt/tenstorrent/sfpi}/compiler/bin/riscv-tt-elf
hw=$metal/tt_metal/hw
work=${1:?new output directory}
mkdir "$work"
cd "$work"
printf 'void kernel_main();\n' >kernel_includes.hpp
python3 -B "$(dirname "$src")/tiled66.py" >>kernel_includes.hpp
git -C "$metal" rev-parse HEAD
"$prefix-g++" --version |sed -n '1p'
sha256sum "$src" kernel_includes.hpp
includes=(-I.)
for sub in . ttnn ttnn/cpp tt_metal tt_metal/hw/inc tt_metal/tt-llk/common tt_metal/tt-llk/tools/include tt_metal/hostdevcommon/api tt_metal/api tt_metal/hw/ckernels/blackhole/metal/{common,llk_io} tt_metal/hw/inc/internal/tt-1xx{,/blackhole,/blackhole/blackhole_defines,/blackhole/noc} tt_metal/tt-llk/tt_llk_blackhole/{common/inc,llk_lib} tt_metal/hw/firmware/src/tt-1xx;do
    includes+=("-I$metal/$sub")
done
nice -n 15 timeout 30 "$prefix-g++" -O2 -std=c++17 -ftt-nttp -ftt-constinit -ftt-consteval -ftt-no-dyninit -fno-exceptions -fno-rtti -fno-use-cxa-atexit -Wall -Werror -Wno-error=deprecated-declarations -Wno-error=multistatement-macros -Wno-error=parentheses -Wno-error=unused-but-set-variable -Wno-unused-variable -Wno-unused-function --param=min-pagesize=0 -mcpu=tt-bh -fno-tree-loop-distribute-patterns "${includes[@]}" \
 -DIS_NOT_POW2_NUM_L1_BANKS=1 -DLOG_BASE_2_OF_NUM_DRAM_BANKS=3 -DNUM_DRAM_BANKS=8 -DNUM_L1_BANKS=130 -DPCIE_NOC_X=19 -DPCIE_NOC_Y=24 -DTENSIX_FIRMWARE -DLOCAL_MEM_EN=0 -DDISABLE_SFPLOADMACRO -DPROCESSOR_INDEX=0 -DCOMPILE_FOR_BRISC -DPROGRAMMABLE_CORE_TYPE=0 -DARCH_BLACKHOLE -DDISPATCH_MESSAGE_ADDR=4290184248 -DKERNEL_BUILD '-DFULL_KERNEL_NAME="tiled66/"' -DNOC_INDEX=1 -DNOC_MODE=0 -DKERNEL_COMPILE_TIME_ARGS=2,4096 \
 -c "$hw/firmware/src/tt-1xx/brisck.cc" -o brisck.o
"$prefix-size" brisck.o
"$prefix-nm" -SC brisck.o |grep -E 'kernel_main'
sha256sum brisck.o
fw=${BRISC_FW:-$HOME/.cache/tt-metal-cache/220704126839417558/firmware/brisc/brisc_weakened.elf}
ldscript=$metal/runtime/hw/toolchain/blackhole/kernel_brisc.ld
sha256sum "$fw" "$ldscript"
nice -n 15 timeout 20 "$prefix-g++" -O2 -mcpu=tt-bh -Wl,--just-symbols="$fw" -Wl,-z,max-page-size=16 -Wl,-z,common-page-size=16 -nostartfiles -Wl,--emit-relocs -flto=1 -flto-partition=one -T "$ldscript" brisck.o "$metal/runtime/hw/lib/blackhole/substitutes.o" -o brisc.elf
"$prefix-size" brisc.elf
"$prefix-nm" -SC brisc.elf |grep -E 'kernel_main'
test -z "$("$prefix-nm" -u brisc.elf)"
sha256sum brisc.elf
