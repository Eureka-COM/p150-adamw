# p150a | AdamW

Tenstorrent Blackhole（p150a）の上で AdamW の重み更新を実行し、PyTorch の CUDA 版と**FP32 のビット単位で同じ結果**を出すためのカーネルと、その検証記録です。

[Apache-2.0](LICENSE)（自作コード） ・ [第三者のライセンス](THIRD_PARTY.md) ・ [English summary](#english-summary)

## 現在の状態

**シミュレーターでの開発は完了しています（2026-12-15）。実機での確認はまだです。**

| 項目 | 状態 |
|---|---|
| 1チップのシミュレーター（ttsim）で、PyTorch CUDA とビット単位で一致 | 確認済み |
| 保存した状態から別プロセスで再開しても、続けて実行した場合と一致 | 確認済み |
| p150a 実機での一致と速度 | 実機の到着待ち |
| 4枚に分けたときの一致 | 未確認 |

## 何を作ったか

[adamw_kernel.cpp](adamw_kernel.cpp) が、検証を通したカーネルの本体です。1つのソースを、Tenstorrent のデータ移動コア向けと CUDA 向けの両方でコンパイルします。

- 浮動小数点を使わない：加算・乗算・割り算・平方根を、すべて整数の操作で FP32 の丸めどおりに計算します。機器ごとの演算器の差が結果に出ません。
- PyTorch と同じ順序で計算する：`torch.optim.AdamW`（`foreach=False`、`fused=False`）の計算順と丸めに合わせています。
- 係数はホストで計算する：学習率・β₁・β₂・ε・重み減衰と更新回数から、バイアス補正を含む7つの定数をホストで作って渡します。

## 何でどう検証したか

正解は「同じ入力を標準の PyTorch AdamW に RTX 5090 で計算させた結果」です。シミュレーター上の結果をこれと1語ずつ（FP32 の32ビットすべて）比べました。誤差の大きさではなく、全ビットの一致を合格の条件にしています。

| 用途 | 使ったもの |
|---|---|
| Tenstorrent 側 | ttsim 1.18.0（Blackhole 1チップ）、tt-metal `eb803bb1529b` |
| 正解の計算 | RTX 5090、PyTorch 2.14.1+cu130、CUDA 13.0 |
| 第三の検算 | Python の整数だけで FP32 の丸めを再現した別実装（[integer106.py](evidence/integer106.py)） |
| 数値の形式 | FP32 のみ |

検証は次の3段階です。

1. 単体の更新：境界値や例外値を含む入力で、4回ずつ更新して比べました。
2. 小さなモデルの学習：Memory Mosaics 型のブロック（MosaicBlock）の先頭1層だけを使う小型モデル（G3）で、順伝播・逆伝播・AdamW を通しで実行しました。
3. 中断と再開：途中で状態を保存し、別のプロセスで読み込んで続けた結果を、続けて実行した結果と比べました。

## 主な結果

| 試験 | 比べた量 | 結果 |
|---|---:|---|
| 初めて使う44条件（β₁ を0〜1−2⁻²⁰の11通り、NaN・無限大を含む） | 540,672語 | 全一致 |
| 境界条件32ケース（β₁=0、ゼロの符号など） | 393,216語 | 全一致 |
| G3 モデルの2回の更新（勾配・重み・両モーメント） | 1,632,578語 | 全一致 |
| シミュレーターへ転送した直後の入力と状態の読み戻し | 1,232,624語 | 全一致 |
| 別プロセスで再開した後半50回の更新 | 153,600語 | 全一致 |
| 実際の勾配を使った8回の更新 | 4,799,424語 | 全一致 |
| 極端な値（最大の有限値どうしの差など） | 61,440語 | 全一致 |

G3 の設定はバッチ1・長さ64・幅128・4ヘッド、学習率0.0005、β₁=0.25、β₂=0.99、ε=10⁻⁶、重み減衰0.01 です。詳しい条件と数え方は[第107回の結果](evidence/RESULT107.md)にあります。

### 途中で見つけて直した不一致

β₁ が0.5以下のとき、旧版のカーネルは一次モーメントの末尾のビットが CUDA とずれることがありました。

- 最小の例：β₁=0、勾配が1のあと2⁻³⁰。CUDA は2回目の一次モーメントに2⁻³⁰を残しますが、旧版は0になりました。
- 原因：補間の計算を常に同じ端点から始めていたため、桁落ちで小さな値が消えていました。
- 直し方：β₁ に応じて、近い方の端点から補間するようにしました。詳しくは[第105回の結果](evidence/RESULT105.md)にあります。

### 独立した監査

別の担当者6名が読み取り専用で結果の原本を調べ直しました。集計の数え違いと、改ざんした記録を通してしまう検査の穴を見つけ、直しています。内容は[監査の記録](evidence/REVIEW106.md)にあります。担当者は同じ作業環境のAIエージェントで、第三者機関による認証ではありません。

## 手元で確かめる

確認は2種類あります。どちらも Python 3.10 以上の標準ライブラリだけで動き、GPU や Tenstorrent のソフトウェアは要りません。

| 確認 | 分かること | 必要なもの |
|---|---|---|
| 計算の確認 | 記録した結果が、独立に書いた正しい丸めの計算と一致する | このリポジトリだけ |
| 原本の確認 | シミュレーターと CUDA の出力そのものが1語ずつ一致する | リリースの数値原本（圧縮して約165MB） |

### 計算の確認

```sh
git clone https://github.com/Eureka-COM/p150-adamw.git
cd p150-adamw
python3 -B verify_reference.py
```

44条件の入力を決まった乱数の種から作り直し、整数だけの別実装で4回ずつ更新します。各1,024語のハッシュを、記録表 [challenge106.tsv](evidence/challenge106.tsv) にある CUDA とシミュレーターの共通の結果と照合します。10秒ほどで終わります。

```text
cases 44  slices 528  words 540,672  mismatched 0
PASS
```

記録を1か所でも書き換えると失敗すること、カーネルのハッシュが合うことも、試験で確かめられます。

```sh
python3 -B -m unittest -v test_verify_reference
```

### 原本の確認

[リリース `evidence-v1`](https://github.com/Eureka-COM/p150-adamw/releases/tag/evidence-v1) にある数値原本を展開して照合します。原本は第105〜107回の比較に使った37ファイルです。第103・104回に保存した CUDA の基準2本も含みます。

```sh
curl -LO https://github.com/Eureka-COM/p150-adamw/releases/download/evidence-v1/p150-adamw-evidence-arrays.tar.gz
tar -xzf p150-adamw-evidence-arrays.tar.gz
python3 -B verify_raw.py p150-adamw-evidence-arrays
```

まず全ファイルのハッシュを、実行時に記録した一覧（[evidence/proof107.json](evidence/proof107.json) など）と照合します。次に、シミュレーターの出力と CUDA の出力を FP32 の1語ずつ比べます。ゼロの符号や NaN のビット列も区別します。

```text
OK   105 boundary cases, candidate kernel: 393,216 words
OK   105 boundary cases, old kernel differs (negative control): 393,216 words
OK   106 challenge cases: 540,672 words
OK   107 G3 two updates, 174 slices: 1,632,578 words
OK   107 G3 eight updates from real gradients: 4,799,424 words
OK   107 resumed updates 51-100: 153,600 words
OK   107 extreme values: 61,440 words
PASS
```

2行目は対照の試験です。直す前のカーネルの出力が CUDA と食い違うことを確かめ、比較の仕組みが差を見逃さないことを示します。

どちらの確認も保存した出力を照合するものです。CUDA やシミュレーターでの計算をやり直すわけではありません。

## 対象外と未確認

- 実機：p150a 実機での一致と速度は、まだ測っていません。シミュレーターは処理時間を再現しないため、速度は評価していません。
- 複数チップ：4枚に分けて計算したときの一致は確かめていません。
- ほかの設定：FP32 以外の精度、試していない形状や係数、ほかのオプティマイザーは対象外です。
- 任意の入力：試した入力での一致であり、すべての入力での一致を数学的に保証するものではありません。極端な値では CUDA もこのカーネルも NaN や無限大を返し、両者はそこまで一致します。
- 計算のやり直し：CUDA やシミュレーターでの再実行には非公開の関連リポジトリと、GPU・シミュレーターの環境が必要です。

## ファイルの案内

```
p150-adamw/
├─ README.md               … この説明
├─ adamw_kernel.cpp        … 検証を通したカーネル
├─ verify_reference.py     … 計算の確認
├─ verify_raw.py           … 原本の確認
├─ evidence/               … 第105〜107回の証跡（一覧は evidence/README.md）
├─ HISTORY.md              … 第2回からの記録と、外したファイルの置き場所
└─ LICENSE ほか            … ライセンスと第三者の許諾文
```

第104回までの試験コードとログは、直す前のカーネルでの記録なので、最新版から外しました。タグ [`history-before-cleanup`](https://github.com/Eureka-COM/p150-adamw/tree/history-before-cleanup) で、外す前の全ファイルを見られます。

## English summary

A bit-exact AdamW update kernel for Tenstorrent Blackhole (p150a). [adamw_kernel.cpp](adamw_kernel.cpp) emulates FP32 rounding with integer operations only, and the same source builds for the Tenstorrent data-movement core and for CUDA.

On the ttsim functional simulator (1 chip, FP32), every result word matched PyTorch's `torch.optim.AdamW` (`foreach=False`, `fused=False`) on an RTX 5090. This covers 44 unseen edge-case configurations (540,672 words), two training steps of a small Memory Mosaics-style model (1,632,578 words), and checkpoint resume in a separate process. Results on real p150a hardware, performance, and multi-chip runs are not yet verified.

Run `python3 -B verify_reference.py` (Python 3.10+, standard library only). It regenerates the 44 cases from their fixed seed, replays them with an independent integer reference, and checks every recorded hash in [challenge106.tsv](evidence/challenge106.tsv).

To check the raw outputs themselves, download `p150-adamw-evidence-arrays.tar.gz` (about 165 MB compressed) from the [`evidence-v1` release](https://github.com/Eureka-COM/p150-adamw/releases/tag/evidence-v1) and run `python3 -B verify_raw.py p150-adamw-evidence-arrays`. It verifies the SHA-256 of all 37 array files and compares simulator and CUDA outputs word by word.

Rounds 2-104 used an earlier kernel and were removed from `main`; the tag [`history-before-cleanup`](https://github.com/Eureka-COM/p150-adamw/tree/history-before-cleanup) keeps them.

## ライセンス

このリポジトリの自作コードには [Apache License, Version 2.0](LICENSE) を適用します。第三者に由来するコード、係数、同梱物には元の著作権表示とライセンスが適用されます。[出典・変更点・許諾文](THIRD_PARTY.md) と [Mojolearn の NOTICE](mojolearn-NOTICE) を参照してください。

Original code in this repository is licensed under the [Apache License, Version 2.0](LICENSE). Third-party material retains its respective license and copyright notices. See [THIRD_PARTY.md](THIRD_PARTY.md).
