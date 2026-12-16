# p150a | AdamW

Tenstorrent Blackhole（p150a）の上で AdamW の重み更新を実行し、PyTorch `2.14.1+cu130` の CUDA 版（`foreach=True` の既定経路と `foreach=False, fused=False` の `single` 経路）と **FP32 のビット単位で同じ結果** を出すためのカーネルと、その検証記録です。

[Apache-2.0](LICENSE)（自作コード） ・ [第三者のライセンス](THIRD_PARTY.md) ・ [English summary](#english-summary)

## 現在の状態

**シミュレーターでの開発は完了しています（2026-12-16）。実機での確認はまだです。**

| 項目 | 状態 |
|---|---|
| 単体更新（1チップ ttsim）：PyTorch CUDA 既定経路（`foreach=True, fused=False`）とのビット一致（未見種を含む） | 確認済み |
| 単体更新（1チップ ttsim）：PyTorch CUDA `single` 経路（`foreach=False, fused=False`）とのビット一致（未見種を含む） | 確認済み |
| 単体更新：更新回数 `2²⁴ = 16,777,216` を跨ぐ FP32 ステップ飽和（`cross_2p24`）の一致（両経路） | 確認済み |
| G3 21パラメータ実勾配8更新（64コア・226ページ）・別プロセス再開（1チップ ttsim、新版 `81e13e51…`） | **`foreach`・`single` 両経路で確認済み** |
| G3 モデルの順伝播・逆伝播込み通し2更新（1チップ ttsim、第107回） | **旧版 `5e231eb2…` の `single` 経路のみ確認済み**（新版・`foreach` 未実施） |
| `fused=True` 経路 | 対象外（理由は「対象外と未確認」参照） |
| p150a 実機での一致と速度 | 実機の到着待ち |
| 4枚に分けたときの一致 | 未確認 |

## 何を作ったか

[adamw_kernel.cpp](adamw_kernel.cpp) が、検証を通したカーネルの本体（SHA-256 `81e13e51…`）です。1つのソースを、Tenstorrent のデータ移動コア向けと CUDA 向けの両方でコンパイルします。

- 浮動小数点を使わない：加算・乗算・割り算・平方根を、すべて整数の操作で FP32 の丸めどおりに計算します。機器ごとの演算器の差が結果に出ません。
- 2つの PyTorch 計算経路を切り替える：ランタイム引数は **20語が必須**（19語のままの旧ランチャーは後方互換なし）で、20語目の `mode` で `PATH_SINGLE = 0`（`foreach=False, fused=False`）と `PATH_FOREACH = 1`（`foreach=True, fused=False`、CUDA 既定）を切り替えます。呼び出しには公式ランチャー [adamw_launcher.py](adamw_launcher.py) を使用してください（`evidence/adam52.cpp`・`evidence/tiled66.*` は修正前の履歴用です）。
  - `single`：`√v` にホストで計算した逆数 `f32(1 / √(1 - β₂^t))` を掛けます。
  - `foreach`：`√v` を `f32(√(1 - β₂^t))` で IEEE 正確除算します。
- 係数はホストで計算する：学習率・β₁・β₂・ε・重み減衰と更新回数から、バイアス補正を含む7つの FP32 定数と `mode` をホストで作って渡します。
- 更新回数の扱い（`2²⁴` 飽和）：PyTorch の `state["step"]` は FP32 テンソルであり、`step += 1` は `2²⁴ = 16,777,216` で増えなくなります。ホスト側も FP32 で1ずつ加算（[integer106.py](evidence/integer106.py) の `next_step`）することで、`2²⁴` を跨いでもビット単位で一致します。

## 何でどう検証したか

正解は「同じ入力を標準の `torch.optim.AdamW` に RTX 5090 で計算させた結果」です。シミュレーター上の結果をこれと1語ずつ（FP32 の32ビットすべて）比べました。誤差の大きさではなく、全ビットの一致を合格の条件にしています。

| 用途 | 使ったもの |
|---|---|
| Tenstorrent 側 | ttsim 1.18.0（Blackhole 1チップ）、tt-metal `eb803bb1529b` |
| 正解の計算 | RTX 5090、PyTorch `2.14.1+cu130`（git `5c4886908584`）、CUDA `13.0` |
| 対象の AdamW 設定 | FP32 のみ、`amsgrad=False`、`maximize=False`、`capturable=False`、`differentiable=False`、GradScaler なし |
| 第三の検算 | Python の整数だけで FP32 の丸めを再現した別実装（[integer106.py](evidence/integer106.py)） |

検証は次の4段階です。

1. 2経路の網羅的な境界・意地悪試験（第108回）：`foreach`（CUDA 既定）と `single` の両方で、PyTorch 既定値・極端なハイパーパラメータ・subnormal・huge・NaN/Inf 状態・負の v・桁落ち・符号付きゼロ・`2²⁴` 跨ぎ（`cross_2p24`）の36条件×12更新と、第106回の44条件×4更新を比べました。
2. 単体の更新（第105〜106回、`single` 経路）：境界値や例外値を含む入力で、4回ずつ更新して比べました。
3. 小さなモデルの学習（第107回、`single` 経路）：Memory Mosaics 型のブロック（MosaicBlock）の先頭1層だけを使う小型モデル（G3）で、順伝播・逆伝播・AdamW を通しで実行しました。
4. 中断と再開（第107回、`single` 経路）：途中で状態を保存し、別のプロセスで読み込んで続けた結果を、続けて実行した結果と比べました。

## 主な結果

| 試験 | 対象経路 | 比べた量 | 結果 |
|---|---|---:|---|
| 意地悪36条件×12更新（未見の新規種、`cross_2p24` 含む、第108回） | `foreach`（CUDA 既定） | 1,327,104語 | 全一致 |
| 意地悪36条件×12更新（未見の新規種、`cross_2p24` 含む、第108回） | `single` | 1,327,104語 | 全一致 |
| 意地悪36条件×12更新（既知種、`cross_2p24` 含む、第108回） | `foreach`（CUDA 既定） | 1,327,104語 | 全一致 |
| 意地悪36条件×12更新（既知種、`cross_2p24` 含む、第108回） | `single` | 1,327,104語 | 全一致 |
| 初めて使う44条件×4更新（第108回、`foreach` 追加） | `foreach`（CUDA 既定） | 540,672語 | 全一致 |
| 初めて使う44条件×4更新（第106・108回、NaN・無限大を含む） | `single` | 540,672語 | 全一致 |
| G3 21パラメータ実勾配8更新（64コア・226ページ、第108回） | `foreach`（CUDA 既定） | 4,799,424語 | 全一致 |
| G3 21パラメータ実勾配8更新（64コア・226ページ、第108回） | `single` | 4,799,424語 | 全一致 |
| 別プロセスで再開した後半50回の更新（第108回） | `foreach`（CUDA 既定） | 153,600語 | 全一致 |
| 別プロセスで再開した後半50回の更新（第108回） | `single` | 153,600語 | 全一致 |
| 境界条件32ケース（β₁=0、ゼロの符号など、第105回、旧版 `5e231eb2…`） | `single` | 393,216語 | 全一致 |
| G3 モデルの順伝播・逆伝播込み2回の更新（第107回、旧版 `5e231eb2…`） | `single` | 1,632,578語 | 全一致 |
| シミュレーターへ転送した直後の入力と状態の読み戻し（第107回、旧版 `5e231eb2…`） | `single` | 1,232,624語 | 全一致 |
| 別プロセスで再開した後半50回の更新（第107回、旧版 `5e231eb2…`） | `single` | 153,600語 | 全一致 |
| 実際の勾配を使った8回の更新（第107回、旧版 `5e231eb2…`） | `single` | 4,799,424語 | 全一致 |
| 極端な値（最大の有限値どうしの差など、第107回、旧版 `5e231eb2…`） | `single` | 61,440語 | 全一致 |

第108回の詳しい条件・対照（`single` vs `foreach` で75,582語差、`cross_2p24` の整数ステップ vs FP32 ステップで197語差）・原本の SHA-256 は [第108回の結果](evidence/RESULT108.md) と [proof108.json](evidence/proof108.json) にあります。G3 の設定（バッチ1・長さ64・幅128・4ヘッド、lr=0.0005、β₁=0.25、β₂=0.99、ε=10⁻⁶、wd=0.01）と数え方は [第107回の結果](evidence/RESULT107.md) にあります。

### 途中で見つけて直した不一致

1. **β₁ ≤ 0.5 の補間誤差（第105回）**：一次モーメントの補間を常に同じ端点から始めていたため、桁落ちで小さな値が消えていました（最小例：β₁=0、勾配 1 → 2⁻³⁰）。近い方の端点から補間するように直しました（[RESULT105.md](evidence/RESULT105.md)）。
2. **`foreach` 経路の分母除算と `2²⁴` ステップ飽和（第108回）**：CUDA 既定の `foreach=True` は `√v` を `f32(√(1 - β₂^t))` で直接割るため、逆数乗算の `single` 経路とずれます（意地悪36条件で75,582語差）。またホスト側が整数でステップを数えると、`2²⁴` を跨いだときに FP32 で飽和する PyTorch とずれます（`cross_2p24` で197語差）。両方を第108回で解消しました（[RESULT108.md](evidence/RESULT108.md)）。

### 独立した監査

第106回の時点で別の担当者6名が読み取り専用で結果の原本を調べ直し、集計の数え違いと検査の穴を修正しています（[監査の記録](evidence/REVIEW106.md)）。担当者は同じ作業環境のAIエージェントで、第三者機関による認証ではありません。

## 手元で確かめる

確認は2種類あります。どちらも Python 3.10 以上の標準ライブラリだけで動き、GPU や Tenstorrent のソフトウェアは要りません。

| 確認 | 分かること | 必要なもの |
|---|---|---|
| 計算の確認 | 第106回・第108回の記録（`single` と `foreach`、`cross_2p24` を含む）が、独立した整数実装と一致する | このリポジトリだけ |
| 原本の確認 | 第105〜108回のシミュレーターと CUDA の生出力が1語ずつ一致する | リリースの数値原本（`evidence-v2`・`evidence-v1`） |

### 計算の確認

```sh
git clone https://github.com/Eureka-COM/p150-adamw.git
cd p150-adamw
python3 -B verify_reference.py
```

第106回の44条件×4更新と第108回の意地悪36条件×12更新を決まった乱数の種から作り直し、整数だけの別実装で `single` と `foreach` の両経路を実行して、記録表（[challenge106.tsv](evidence/challenge106.tsv)、[challenge108.tsv](evidence/challenge108.tsv)、[nasty108.tsv](evidence/nasty108.tsv)、[unseen108.tsv](evidence/unseen108.tsv)）のハッシュと全スライス照合します。45秒ほどで終わります。

```text
cases 44  slices 528  words 540,672  mismatched 0
c108 cases 44  slices 528  words 540,672 (x2 paths)  mismatched 0
nasty108 cases 36  slices 1296  words 1,327,104 (x2 paths)  mismatched 0
unseen108 cases 36  slices 1296  words 1,327,104 (x2 paths)  mismatched 0
PASS
```

対象表（`challenge106.tsv`・`challenge108.tsv`・`nasty108.tsv`・`unseen108.tsv`）のハッシュや第108回原本ファイルの改ざんを検出できること、カーネル・ランチャー・台帳のハッシュが合うことも、試験で確かめられます。

```sh
python3 -B -m unittest -v test_verify_reference
```

### 原本の確認（第105〜108回）

第108回の数値原本（`foreach`・`single` 両経路、未見種・G3 8更新・別プロセス再開を含む全23ファイル）は[リリース `evidence-v2`](https://github.com/Eureka-COM/p150-adamw/releases/tag/evidence-v2)から展開して照合できます。

```sh
curl -LO https://github.com/Eureka-COM/p150-adamw/releases/download/evidence-v2/p150-adamw-evidence-round108.tar.gz
tar -xzf p150-adamw-evidence-round108.tar.gz
python3 -B verify_raw.py p150-adamw-evidence-round108
```

第105〜107回（`single` 経路、37ファイル、圧縮約158MB）の数値原本も[リリース `evidence-v1`](https://github.com/Eureka-COM/p150-adamw/releases/tag/evidence-v1)に残しています。

```sh
curl -LO https://github.com/Eureka-COM/p150-adamw/releases/download/evidence-v1/p150-adamw-evidence-arrays.tar.gz
tar -xzf p150-adamw-evidence-arrays.tar.gz
python3 -B verify_raw.py p150-adamw-evidence-arrays
```

どちらもまず全ファイルのハッシュを [evidence/proof105.json](evidence/proof105.json)〜[proof108.json](evidence/proof108.json) と照合し、次にシミュレーターと CUDA の出力を FP32 の1語ずつ比べます（ゼロの符号や NaN のビット列も区別）。

どちらの確認も保存した出力を照合するものです。CUDA やシミュレーターでの計算をやり直すわけではありません。

## 対象外と未確認

- **`fused=True` 経路**：対象外です。`fused` の重み減衰・更新式自体は既存の整数 FP32 演算で再現できますが、バイアス補正の `1 - powf(β, t)` に IEEE 正確丸めではない CUDA 固有の `__nv_powf`（CUDA 13.0 仕様の最大誤差 **4 ULP**、NVIDIA プロプライエタリな `libdevice` 実装に依存）を使い、標準の `β₂ = 0.999` でも `t = 102` で倍精度 `pow` と 8 ULP、`β₂ = 0.99` でも `t = 22` でずれます（ランダム200万点実測で 4,112 点不一致）。CUDA 版に依存せずホスト側で `__nv_powf` の値を再現することが困難であり、プロプライエタリ実装の係数を Apache-2.0 で公開することも避けるため対象外としています（詳細は [RESULT108.md](evidence/RESULT108.md)）。
- **PyTorch の版依存**：確認対象は PyTorch `2.14.1+cu130`（CUDA `13.0`）です。別バージョンでは各経路の内部演算順が変わる可能性があります。
- **G3 モデルの順伝播・逆伝播込み通し2更新**：第107回で旧版カーネル（`5e231eb2…`）の `single` 経路でのみ確認しています。新版カーネル（`81e13e51…`）では、G3 21パラメータ実勾配8更新（64コア・226ページ）と別プロセス再開を `foreach`・`single` 両経路で確認済みです。
- **実機**：p150a 実機での一致と速度は、まだ測っていません。シミュレーターは処理時間を再現しないため、速度は評価していません。
- **複数チップ**：4枚に分けて計算したときの一致は確かめていません。
- **ほかの設定**：FP32 以外の精度、`amsgrad=True`、`maximize=True`、`capturable=True`、`differentiable=True`、GradScaler 併用、ほかのオプティマイザーは対象外です。
- **任意の入力**：試した入力での一致であり、すべての入力での一致を数学的に保証するものではありません。極端な値では CUDA もこのカーネルも NaN や無限大を返し、両者はそこまで一致します。
- **計算のやり直し**：CUDA やシミュレーターでの再実行には非公開の関連リポジトリと、GPU・シミュレーターの環境が必要です。

## ファイルの案内

```
p150-adamw/
├─ README.md               … この説明
├─ adamw_kernel.cpp        … 検証を通したカーネル（single / foreach 対応、20語引数必須）
├─ adamw_launcher.py       … TT-Metal 向け公式ホストランチャー（20語引数・FP32ステップ飽和）
├─ verify_reference.py     … 計算の確認（第106回・第108回）
├─ verify_raw.py           … 原本の確認（第105〜108回）
├─ evidence/               … 第105〜108回の証跡（一覧は evidence/README.md）
├─ HISTORY.md              … 第2回からの記録と、外したファイルの置き場所
└─ LICENSE ほか            … ライセンスと第三者の許諾文
```

第104回までの試験コードとログは、直す前のカーネルでの記録なので、最新版から外しました。タグ [`history-before-cleanup`](https://github.com/Eureka-COM/p150-adamw/tree/history-before-cleanup) で、外す前の全ファイルを見られます。

## English summary

A bit-exact FP32 AdamW update kernel for Tenstorrent Blackhole (p150a). [adamw_kernel.cpp](adamw_kernel.cpp) (SHA-256 `81e13e51…`) emulates IEEE-754 binary32 rounding with integer operations only, and the same source builds for the Tenstorrent data-movement core and for CUDA.

On the ttsim 1.18.0 functional simulator (1 chip, FP32), every output word matched PyTorch `2.14.1+cu130` (CUDA `13.0`, RTX 5090) `torch.optim.AdamW` (`amsgrad=False`, `maximize=False`, `capturable=False`, `differentiable=False`, no AMP GradScaler) across **both** supported execution paths:
- **`foreach=True, fused=False`** (PyTorch CUDA default, runtime `mode=1`): divides `sqrt(v)` by `f32(sqrt(1 - beta2**t))`.
- **`foreach=False, fused=False`** (`single`, runtime `mode=0`): multiplies `sqrt(v)` by `f32(1 / sqrt(1 - beta2**t))`.

Host step tracking matches PyTorch's FP32 `state["step"] += 1` counter, which saturates at `2**24 = 16,777,216` (verified across the `cross_2p24` boundary). Use [adamw_launcher.py](adamw_launcher.py) to invoke `adamw_kernel.cpp` with the mandatory 20-word runtime argument vector (`evidence/adam52.cpp` and `evidence/tiled66.*` are legacy pre-fix history). Both `foreach` and `single` are verified on the certified kernel (`81e13e51…`) across 36 adversarial edge cases over 12 updates on both the original and fresh unseen seeds (1,327,104 words each), 44 challenge cases over 4 updates (540,672 words each), 8 real-gradient G3 21-parameter updates across 64 cores / 226 pages (4,799,424 words each), and 100-step separate-process checkpoint resume (153,600 resumed words each). The full G3 forward+backward+update 2-step trace (1,632,578 words) was run in Round 107 on the previous kernel (`5e231eb2…`, `single` path).

**Out of scope:** `fused=True` is explicitly excluded. While the fused update arithmetic itself can be reproduced with our integer FP32 primitives, PyTorch's CUDA fused kernel computes `1 - powf(beta, step)` via CUDA's non-IEEE `__nv_powf` (up to 4 ULP error per CUDA 13.0 Programming Guide; differs from double-precision `pow` starting at `t=22` for `beta2=0.99` and `t=102` for `beta2=0.999`, 4,112 mismatches out of 2,000,000 random pairs) whose exact values depend on proprietary NVIDIA `libdevice` internals and CUDA version. Results on real p150a hardware, performance, and multi-chip runs are also not yet verified.

Run `python3 -B verify_reference.py` (Python 3.10+, standard library only) to regenerate the Round 106 (44 cases) and Round 108 (36 adversarial cases) inputs from fixed seeds, replay both `single` and `foreach` with the independent integer reference, and verify every slice SHA-256 against [challenge106.tsv](evidence/challenge106.tsv), [challenge108.tsv](evidence/challenge108.tsv), [nasty108.tsv](evidence/nasty108.tsv), and [unseen108.tsv](evidence/unseen108.tsv). Run `python3 -B -m unittest -v test_verify_reference` to check tamper detection and manifest hashes.

To check the Round 108 (`single` and `foreach`, including unseen seed, G3 8-step 64-core updates, and separate-process resume; 23 files) raw outputs directly, download `p150-adamw-evidence-round108.tar.gz` from the [`evidence-v2` release](https://github.com/Eureka-COM/p150-adamw/releases/tag/evidence-v2) and run `python3 -B verify_raw.py p150-adamw-evidence-round108`. Round 105-107 (`single` path; 37 files, about 158 MB compressed) raw outputs remain available in [`evidence-v1`](https://github.com/Eureka-COM/p150-adamw/releases/tag/evidence-v1) (`python3 -B verify_raw.py p150-adamw-evidence-arrays`).

Rounds 2-104 used an earlier kernel and were removed from `main`; the tag [`history-before-cleanup`](https://github.com/Eureka-COM/p150-adamw/tree/history-before-cleanup) keeps them.

## ライセンス

このリポジトリの自作コードには [Apache License, Version 2.0](LICENSE) を適用します。第三者に由来するコード、係数、同梱物には元の著作権表示とライセンスが適用されます。[出典・変更点・許諾文](THIRD_PARTY.md) と [Mojolearn の NOTICE](mojolearn-NOTICE) を参照してください。

Original code in this repository is licensed under the [Apache License, Version 2.0](LICENSE). Third-party material retains its respective license and copyright notices. See [THIRD_PARTY.md](THIRD_PARTY.md).
