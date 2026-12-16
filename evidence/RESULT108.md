# 第108回の結果：`foreach`（CUDA 既定）経路と FP32 ステップ数飽和の対応、`fused` 経路の調査

- 実施日：2026-12-16（JST）
- 正解環境：RTX 5090、PyTorch `2.14.1+cu130`（git `5c4886908584`）、CUDA `13.0`
- シミュレーター：ttsim 1.18.0（SHA-256 `e743906db23c1f94…`）、tt-metal `eb803bb1529b`
- 新カーネル：[adamw_kernel.cpp](../adamw_kernel.cpp) SHA-256 `81e13e51fdc8a183ad1fb8e592b5a77c3770db14920f7800151cb51071993716`
- 旧カーネル（第105〜107回、`single` 専用）：SHA-256 `5e231eb20e6af0be352478dc9185221c4a676c18c644272a7b958c3b7d74d11f`

## 1. 背景と変更点

第105〜107回のカーネル（`5e231eb2…`）は `torch.optim.AdamW(foreach=False, fused=False)`（`single` 経路）と一致していましたが、CUDA で `foreach` と `fused` を省略したときの PyTorch 既定経路は `foreach=True` です。また、PyTorch は更新回数 `state["step"]` を FP32 テンソルで保持するため、`2**24 = 16,777,216` で加算が飽和します。

第108回では次の変更を行いました。

1. **`foreach` 経路の追加**：`adamw_kernel.cpp` のランタイム引数 19（`Config::mode`）で `PATH_SINGLE = 0` と `PATH_FOREACH = 1` を切り替えられるようにしました。`foreach` では分母の計算を `mul(sqrt_bits(v), scale)` から `divide(sqrt_bits(v), scale)` に切り替え、ホストから `scale = f32((1 - β₂^t)**0.5)` を渡します。`single` 経路の演算式・順序は1ビットも変えていません。
2. **FP32 ステップ数管理**：ホスト側および整数参照実装 [integer106.py](integer106.py) に `step_f32` / `next_step` を追加し、PyTorch と同じ FP32 の `step + 1.0f`（`2**24` で飽和）に揃えました。
3. **コメント整理**：`adamw_kernel.cpp` に残っていた旧ファイル分割時のコメントを現在の単独ファイル構成に合わせて修正しました。

### ランタイム引数を選んだ理由
TT-Metalium の `runtime_args`（20語、80バイト）で `mode` を渡すことで、単一のソース・単一のコンパイル済みバイナリキャッシュのまま `single` と `foreach` を切り替えられます。ソフトウェア FP32 演算に対して整数比較1回の負荷は1%未満です。CUDA 向けには既存の `tiled_66`（`PATH_SINGLE` 既定）を保ったまま `tiled_66_mode` を追加し、`nvcc -arch=sm_120` でのコンパイルを確認しました。

## 2. 検証条件と結果

入力生成の種：
- 意地悪36条件（[nasty108.py](nasty108.py)）：`198352902024766231717758049466029669890`（各1,024語×12更新。標準設定、極端な学習率・重み減衰・ε、subnormal、huge、NaN/Inf 状態、負の v、桁落ち、符号付きゼロ、`2**24` 跨ぎの `cross_2p24` を含む）
- 意地悪36条件・未見の新しい種（[nasty108.py](nasty108.py) `UNSEEN_SEED`）：`92760224154334002928700236757381937201`（カーネル修正後に新規生成、各1,024語×12更新）
- 第106回の44条件（[challenge106.py](challenge106.py)）：`211853908564901833022619119318472744556`（各1,024語×4更新）

| 試験 | 経路 | 比較語数 | 5090 vs ttsim | 5090 vs integer106 | 原本バイナリ SHA-256 |
|---|---|---:|---:|---:|---|
| 意地悪36条件×12更新（`cross_2p24` 含む） | `single` | 1,327,104 | **0語** | **0語** | `0dbd0d0967bc46da6b12fc408ff5ee41eb2f3685faea466dbc9f588ff279a0fe` |
| 意地悪36条件×12更新（`cross_2p24` 含む） | `foreach` | 1,327,104 | **0語** | **0語** | `6d74b2ed019d9433fc9f4e2b28238c1c652469442725cfb3264e99a9849f6dbd` |
| 意地悪36条件×12更新（未見の新規種、`cross_2p24` 含む） | `single` | 1,327,104 | **0語** | **0語** | `1ac5bf272f8cc59a66cca99b2c094c846942cbcde6f7acff58103909cf9a0b53` |
| 意地悪36条件×12更新（未見の新規種、`cross_2p24` 含む） | `foreach` | 1,327,104 | **0語** | **0語** | `87a095082c04781deb1e8ad6c7598c8f6b731f8fdb8a7cf5a6c0466bda7627f3` |
| 第106回44条件×4更新 | `single` | 540,672 | **0語** | **0語** | `ac1a1249ffa96fafcb931a947ea29fbccbd6372c00c5c72c598f48467bfc42b3` |
| 第106回44条件×4更新 | `foreach` | 540,672 | **0語** | **0語** | `5858ae9a719293f898a7225f15a042b820461db47beb3438d20a782c255721fc` |

- `challenge108.tsv` の `single_sha256` は、既存の [challenge106.tsv](challenge106.tsv) の `shared_sha256` と528スライスすべて一致しました（旧版との互換を確認）。
- 結果の表は [nasty108.tsv](nasty108.tsv)、[unseen108.tsv](unseen108.tsv)、[challenge108.tsv](challenge108.tsv)、原本ファイルのハッシュ一覧は [proof108.json](proof108.json) に記録しました。

### 対照（Negative Control）
- 意地悪36条件（既知種）の `single` vs `foreach`：75,582語が不一致。
- 意地悪36条件（未見の新規種）の `single` vs `foreach`：75,259語が不一致。
- 第106回44条件の `single` vs `foreach`：4,098語が不一致。
- 整数ステップ数（旧ホスト方式）vs FP32 ステップ数（新ホスト方式）：`cross_2p24` の更新12で197語が不一致（[nasty108.tsv](nasty108.tsv) の `int_step_single_sha256` 列に記録）。

## 3. `fused=True` 経路の調査と対象外とした根拠

RTX 5090（PyTorch `2.14.1+cu130`、CUDA `13.0`）で `torch._fused_adamw_` のバイアス補正 `1 - powf(β, t)` を測定しました。

- `torch._fused_adamw_` と `torch.pow`（FP32）は65条件すべてで完全一致し、同じ CUDA `__nv_powf` を使用しています。
- 標準の倍精度計算 `f32(1 - f32(double(β) ** double(t)))` および glibc `libm powf` と比べた不一致点数：
  - `β = 0.99`（t = 1〜20,000）：4点不一致（最初は `t = 22`）
  - `β = 0.999`（t = 1〜20,000）：76点不一致（最初は `t = 102`、`nasty108` の `start99` 更新3で 8 ULP 差）
  - `β = 0.9999`（t = 1〜20,000）：778点不一致（最初は `t = 175`）
  - `β = 1 - 2^-24`（t = 1〜2²⁴ 抽出 3,247点）：125点不一致（`start_big_b2near1` 更新10で 16 ULP 差）
  - ランダム 2,000,000 点：4,112点不一致
- `fused=True` は IEEE 正確丸めではない CUDA 固有の `__nv_powf`（最大 2 ULP 仕様、NVIDIA プロプライエタリな `libdevice` とハードウェア命令 `MUFU.RCP` に依存）および `nvcc` の暗黙の重み減衰 FMA 縮約に依存します。
- プロプライエタリ実装の係数を Apache-2.0 の公開リポジトリに持ち込むことは適切ではなく、CUDA 版や GPU 世代による変化も避けられないため、`fused=True` はビット一致の対象外としました。
