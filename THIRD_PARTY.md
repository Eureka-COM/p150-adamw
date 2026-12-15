# AdamW の試験用定数と更新式の出典

[第44回の定数記録](evidence/fills44.tsv) は実行時に生成した436行。6列目はFP32のビット列。以下の式と係数を使う経路がある。行数にはゼロ、共通定数、繰り返しも含む。

- `arm_gate` 190行は [Arm の expf.c](https://github.com/ARM-software/optimized-routines/blob/cf3b6b370f3d12e8da59d93af4dcc5d68aa291db/math/expf.c) と [exp2f_data.c](https://github.com/ARM-software/optimized-routines/blob/cf3b6b370f3d12e8da59d93af4dcc5d68aa291db/math/exp2f_data.c) の32分割の式を使用。逆対数と多項式の係数を上位と残差に分けて記録。Copyright (c) 2017-2018, Arm Limited. [MIT 許諾文](ARM-MIT.txt)
- `read_softmax` 164行と `sleef_silu` 26行は [SLEEF の misc.h](https://github.com/shibatch/sleef/blob/5a1d179df9cf652951b59010a2d2075372d67f68/src/common/misc.h#L141-L144) と [sleefsimdsp.c](https://github.com/shibatch/sleef/blob/5a1d179df9cf652951b59010a2d2075372d67f68/src/libm/sleefsimdsp.c#L2030-L2041) の係数を含む。範囲縮小で ln(2) の高位と低位を負にした。[probe_fill.py](evidence/probe_fill.py) と [audit_fill.py](evidence/audit_fill.py) でも負の低位を十進数と16進数で使用。Copyright Naoki Shibata and contributors 2010 - 2024. [Boost Software License 1.0](SLEEF-LICENSE.txt)
- [Mojolearn の固定版](https://github.com/mojolearn/mojolearn/tree/a115eb634e4c69b5a79dfad44435f607a2261ad6) の更新順と係数を [TT用](evidence/mojo_update.py) と [検算用C](evidence/mojo_update_reference.c) に移した。ランタイムは含まない。[Apache 2.0](mojolearn-LICENSE) ・ [NOTICE](mojolearn-NOTICE)
- C検算では [SoftFloat 3e](https://github.com/ucb-bar/berkeley-softfloat-3/tree/7ba7965422693f5f45b41378481f25916673d3b1) を別途ビルドして使う。[COPYING](SoftFloat-COPYING.txt) は末尾の空行を1行省略した。
