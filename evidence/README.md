# 証跡の一覧（第105〜108回）

今のカーネル（[adamw_kernel.cpp](../adamw_kernel.cpp)、SHA-256 `81e13e51…`）および旧版（第105〜107回、`single` 専用、SHA-256 `5e231eb2…`）の検証に使った記録とコードです。第105回でカーネルを直したため、第104回より前の「一致」は今の版の証拠にしていません。第105〜107回の記録は消さずにそのまま残しています。

ファイル名の数字は検証の回の番号です。下の表のほかに、カーネルの組み立てと実行に使う部品があります。部品は前の回の番号のまま残しています。

## まず読むもの

| ファイル | 内容 |
|---|---|
| [RESULT108.md](RESULT108.md) | 最新回（第108回）。`foreach`（CUDA 既定）と `single` の2経路対応、FP32 ステップ数飽和（`2**24`）、`fused` 対象外の根拠 |
| [RESULT107.md](RESULT107.md) | 第107回（`single` 経路）。G3 の2回の更新、転送直後の読み戻し、別プロセスでの再開、極端な値 |
| [RESULT106.md](RESULT106.md) | 第106回（`single` 経路）。初めて使う44条件の試験と、β₁=0.25 での G3 の第2更新 |
| [RESULT105.md](RESULT105.md) | 第105回。旧版の不一致の発見と、カーネルの修正 |
| [REVIEW106.md](REVIEW106.md) | 6名による独立した監査と、訂正した点 |

## 回ごとの記録

| 回 | 事前に決めた条件 / 入力生成 | 結果の表 | 照合の記録 | 原本のハッシュ |
|---|---|---|---|---|
| 105 | [FREEZE105.md](FREEZE105.md) | [boundary105.tsv](boundary105.tsv) | [audit105.log](audit105.log) | [proof105.json](proof105.json) |
| 106 | [FREEZE106.md](FREEZE106.md)、[CASES106.md](CASES106.md) | [challenge106.tsv](challenge106.tsv)、[ranges106.tsv](ranges106.tsv) | [audit106.log](audit106.log)、[integer106.log](integer106.log) | [proof106.json](proof106.json) |
| 107 | [RULES107.md](RULES107.md)、[EXTRA107.md](EXTRA107.md) | [ranges107.tsv](ranges107.tsv)、[transfers107.tsv](transfers107.tsv) | [audit107.log](audit107.log) | [proof107.json](proof107.json) |
| 108 | [nasty108.py](nasty108.py) | [nasty108.tsv](nasty108.tsv)、[unseen108.tsv](unseen108.tsv)、[challenge108.tsv](challenge108.tsv) | [RESULT108.md](RESULT108.md) | [proof108.json](proof108.json) |

- 事前に決めた条件：実行する前に、試験の内容と合格の基準を固定した記録です。
- 結果の表：比べた位置、語数、ハッシュを1行ずつ並べた表です。
- 照合の記録：検査コードを保存した出力に当てて得た結果です。
- 原本のハッシュ：実行で保存した各ファイルの SHA-256 です。第108回の数値原本（23ファイル）は[リリース `evidence-v2`](https://github.com/Eureka-COM/p150-adamw/releases/tag/evidence-v2)、第105〜107回の数値原本（37ファイル）は[リリース `evidence-v1`](https://github.com/Eureka-COM/p150-adamw/releases/tag/evidence-v1)にあり、どちらも [verify_raw.py](../verify_raw.py) で照合できます。
- 履歴用ファイル：`evidence/adam52.cpp`・`evidence/tiled66.*` は第105回より前の履歴用です。現行カーネル [adamw_kernel.cpp](../adamw_kernel.cpp) の実行には [adamw_launcher.py](../adamw_launcher.py)（20語引数必須）を使用してください。

## 実行の確かさを示す記録

| ファイル | 内容 |
|---|---|
| [modules107.tsv](modules107.tsv) | 実行中に実際に読み込んだプロジェクトのファイル |
| [sources107.log](sources107.log) | 起動の前後で照合したソースと設定の台帳（672件） |
| [excluded107.log](excluded107.log) | 合格に数えなかった4試行と、その理由 |
| [paired106.log](paired106.log)、[counter106.log](counter106.log) | 旧版と新版を同じ入力で比べた対照 |
| [modelcheck106.log](modelcheck106.log)、[batchcheck106.log](batchcheck106.log) | G3 の入力の取り違えがないことの確認 |

## 検査コードと試験

| ファイル | 内容 |
|---|---|
| [audit105.py](audit105.py)、[audit106.py](audit106.py)、[audit107.py](audit107.py) | 保存した出力を読み、比べる検査コード |
| [integer106.py](integer106.py)、[exact106.py](exact106.py) | 整数だけで FP32 の丸めを再現する別実装（`single` / `foreach`、FP32 ステップ数対応）と、その照合 |
| [nasty108.py](nasty108.py) | 第108回の意地悪36条件の入力生成器（標準ライブラリのみで動作） |
| [oracle105.py](oracle105.py)、[independent104.py](independent104.py) | C の数学ライブラリを使う、もう1つの別実装 |
| [test_boundary105.py](test_boundary105.py)、[test_review106.py](test_review106.py)、[test_replay107.py](test_replay107.py) | 検査コードが改ざんや取り違えを見逃さないことの試験 |

検査コードの多くは、非公開の関連リポジトリ `p150-pytorch` の部品も読み込みます。公開版だけで動くのは、一番上の [verify_reference.py](../verify_reference.py) と [verify_raw.py](../verify_raw.py) です。
