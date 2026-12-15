# AdamW 11　例外値対応版の独立監査

**固定条件で合格。** G3の先頭1層で、入力から逆伝播、初回更新までをBlackhole ttsimの1チップで実行した。標準PyTorch CUDAとの不一致は0/816,289語。出力8,192、MSE 1、入力勾配8,192、重み勾配199,976、更新後の重みと両モーメント各199,976語を比較した。MSEは1.3467371463775635。更新対象は21組すべて。

[先頭1更新と単独8更新の591件](ranges104.tsv) は g3 と opt に分けた。位置はそれぞれ output/0.bin または states.bin と、CUDAのstandard.binの先頭からのバイト数。各行のSHA-256は両側を直接照合した後の共通値。

判定は第103回から固定した例外値対応カーネルと記載の入力・環境に限定する。機能試験、全モデルの学習、実機速度の認定には加算していない。

[事前条件](REVIEW104.md) ・ [第三者の指摘と反証](AUDIT104.md) ・ [原本一覧](proof104.json) ・ [156件の状態別ハッシュ](proof104.tsv) ・ [照合ログ](audit104.log)

## 3つの試験を区別する

- **新規の単独試験**。固定後に抽選したseedで13ケースを各4回更新。転送直後の両側の重み・勾配141,312語と未設定2件を確認した。比較対象は156配列、有限333,312語、NaN 6,912語、正の無限大3,450語、負の無限大390語。計344,064語がRTX 5090、Blackhole ttsim、[別実装の検算](independent104.py)で一致した。両機器の出力1,376,256バイトのSHA-256は `41e62c78b715445aa71c2bec80396885065f3d46127c8bd531fc051c7fd1d1d2`。
- **通常のG3経路**。新しい初期重み・入力・教師。既存の1層実行処理に例外値対応版のカーネルを今回のプロセスで指定。バッチ1、系列長64、幅128、4ヘッド、文書境界なし、FP32。前回の学習③と比べ全21組199,976語が変化した。別環境でseedから再生成した全331,048語が一致。標準CUDAの8回分のうち先頭1回だけを通し試験の対象とした。
- **補足のAdamW単独試験**。[抽出処理](trajectory104.py) で同じ初期重みと標準CUDAの8回分の実勾配だけを入力にした。TTで初期3状態と全勾配を読み戻し、各更新では直前のTT状態を保持。毎回の重みと一次・二次モーメント4,799,424語が全ビット一致した。先頭の状態は通し試験との重複がある。8回の独立した逆伝播は示さない。

## 実行記録

- 例外値対応版のカーネルSHA-256は `293d36e3004bc9ca4c560ec0dbde09fd80f60c32f35670f0ea529deeaee9a714`。第103回から変更なし。従来の有限値専用経路はそのまま残してある。
- 単独13ケースのTT出力はUTC 12時13分03秒に保存終了し、CUDA側は同04秒に開始。標準PyTorch 2.14.1+cu130、CUDA 13.0、RTX 5090。監視110標本、使用率最大5%、使用メモリ最大2,449 MiB。標本間の瞬間値は不明。
- 実行先はWSL。原本を E:\projects\blackhole-p150\features\logs\series104 に保管。各試験の launch.log と raw.log、状態、使用コード、Inspector記録を含む。起動用のスクリプトは admin/series104 に保管。Gitには再検査コード・ハッシュ・要約だけを収録。ハッシュは保存後の改変検出用で、実行ログの第三者署名はない。

## GPUを使わない再検査

Windowsの保存先 features を起点にWSLで実行。監査処理はPython 3.12、Linuxのlibmを使用。rawログや数値配列のないGitの作業コピーでは単体テストだけを実行できる。

```bash
set -eo pipefail
export PYTHONPATH="$PWD/p150-adamw:$PWD/p150-pytorch" CUDA_VISIBLE_DEVICES=""
python3 -B -m unittest test_audit104 test_batch103 test_zero102 test_serial85 test_adam52
python3 -B p150-adamw/replay104.py logs/series102 logs/series103 | diff - p150-adamw/replay104.log
python3 -B p150-adamw/controls104.py logs/series104/proof104-gpu-*/cuda/edge.bin | diff - p150-adamw/controls104.log
python3 -B p150-adamw/audit104.py logs/series104 | diff - p150-adamw/audit104.log
```

[再監査](audit104.py) は固定した入力・実行コードとログ、GPU監視、TT実行モード、生成した更新カーネル、転送後のハッシュ、配列サイズ、非有限値を許す位置、ビット表現、操作順を検査する。[反証試験](test_audit104.py) は一律NaN、NaN表現の差、無限大の符号違い、負ゼロの置換、Noneの取り違えなどを拒否する。
