# p150a | AdamW

[Apache-2.0](LICENSE)（自作コード） ・ [第三者のライセンス](THIRD_PARTY.md)

**SIM完了（2026-12-15）**　Blackhole ttsim 1チップ・FP32でのAdamW開発を完了し、対象版を保守に移した。実機での最終認定は待機中。

- [第107回の完了記録](RESULT107.md)　G3先頭1層の2更新は標準PyTorch CUDAと1,632,578語一致。初回と第2更新を別プロセスで再計算し、受け渡す全599,928語が同一であることを確認した。
- [独立監査](REVIEW106.md) と [更新候補](boundary105.py)　認定対象は第105回の補間順と例外処理を使う版。以前の再現用経路も保存している。
- [保存再開と転送記録](audit107.log)　単独試験は別プロセスで再開した後半50更新の153,600語一致。各試験の重複は合算しない。

実機性能、4枚での全ビット一致、2層42組の連続更新、任意の入力への保証は対象外。対象版で再現可能な差が報告された場合は、該当条件を開き直す。

[第107回　全入力読み戻しとモデル依存記録・別プロセス再開](RESULT107.md) ・ [転送台帳](transfers107.tsv) ・ [照合結果](audit107.log)

[第106回　独立監査とβ₁=0.25でのG3第2更新](RESULT106.md) ・ [反例と修正](REVIEW106.md) ・ [新規試験528件](challenge106.tsv)

[第105回　β₁境界と符号付きゼロの反例・修正候補](RESULT105.md) ・ [全384件の比較](boundary105.tsv)

[AdamW 11　独立監査の結果](RESULT104.md) ・ [指摘と反証](AUDIT104.md) ・ [G3の比較位置とハッシュ](ranges104.tsv)

[AdamW 02〜10　境界値13ケース・100更新と再開](RESULT103.md) ・ [差の記録](audit103.log) ・ [条件](BATCH103.md)

[AdamW 01　ゼロ勾配とモーメントの減衰](RESULT102.md) ・ [252件の照合表](zero102.tsv) ・ [事前条件](ZERO102.md)

[第24回　1チップの第11更新](linked24.log)　CPU併用、MSE 0.9154321551322937。TT勾配199,976語、更新後の3状態599,928語が一致した。第4更新から保存状態の連鎖を再検算した。

[第23回　1チップで第10更新までを再検算](LINKED23.md) ・ [第9・10更新](linked23.log)

[第22回　全21勾配を経由した更新の再検算](LINKED22.md) ・ [連続記録](linked22.log) ・ [CPU基準100件](cpu22.log)

[第21回　順伝播から7テンソルを引き継ぎ第4更新まで照合](LINKED21.md) ・ [実行記録](linked21.log)

[第20回　更新済みの状態を第3回まで接続](LIVE20.md) ・ [全21組の比較](live20.log)

[第19回　全勾配から初回更新・平方根の切り分け](STEP_FROM_TT.md) ・ [21組の照合](step19.log) ・ [平方根](root19.log)

[第16回　実勾配で100更新と別プロセス再開](TWO_STEPS.md) ・ [更新別ログ](series16.log)

[第15回　1層の実勾配を使った初回更新](G3_UPDATE.md) ・ [固定入力](series15.log) ・ [順伝播からの1更新](hybrid_step15.log)

[第14回　AdamW単体の100更新・50＋50更新のビット照合](MOJO_UPDATE.md) ・ [単体結果](series14.log) ・ [各更新の記録](sequence.log)

## 第5回の検証

[結果](series5.log) ・ [実装](batch_restart.py) ・ Windowsの p150-windows で `study.cmd adamw-batches`

異なる4バッチで小型線形層を学習。標準eps=1e-8。TT上に重み・バイアスと両モーメントを保持し、ステップとバッチ位置はホスト管理。CPUと4更新を照合し、相対L2は損失0.071%未満（上限1%）、重みと状態0.338%未満（上限2%）。2更新後に別プロセスから再開し、後半の損失・重み・両モーメント・step・次バッチ位置が20/20完全一致。再開試験の対象は同じ環境の固定入力。

## 第3回の検証

[Qwen2のeps=1e-8](https://github.com/Eureka-COM/p150-huggingface/blob/359a9f55bac2c11584ebfba0533d29fcd4de74c8/standard_restart.py) でAdamWを変更せず、キーのバイアスの中心化とsoftmaxの計算分解を採用。[保存済みG5の結果](https://github.com/Eureka-COM/p150-huggingface/blob/359a9f55bac2c11584ebfba0533d29fcd4de74c8/series3.log) はCPU比較132/132、連続実行と別プロセスの再開で158/158完全一致。学習率0.0005、foreach=False、fused=False、長さ32、1層の2シード。TTとCPUの初回バイアス勾配の符号差は0/64、2更新目は1/64。元のTT経路での差は残る。Windowsのp150-windowsから `study.cmd standard` で実行する。

## 第2回の検証

**別プロセスでTP4の12更新が完全一致。標準epsで最大絶対差9.94×10⁻⁴**　[結果の抜粋](series2.log) ・ [全体の定量評価](https://github.com/Eureka-COM/p150-oss-compat/blob/main/PROGRESS.md)

[保存順の独立検査](check_sampler.py) は保存先の mosaic ディレクトリを引数に取り、WSLのTT-NN用Pythonで実行する。2個と13個の保存点について、合成データの次の位置・乱数状態・目標値・損失を再生。対象は[MosaicBlock](https://github.com/Eureka-COM/p150-pytorch/blob/main/mosaic_train.py)。乱数はホスト側の専用生成器。一般のデータローダーとドロップアウトは対象外。Qwen2の標準epsは調査継続。

[Windowsの実行フォルダ](https://github.com/Eureka-COM/p150-windows) から `study.cmd mosaic1` ・ `study.cmd mosaic4`。対象はBlackholeシミュレーター。

## 保存した入力による検証

[全体の結果と環境の準備](https://github.com/Eureka-COM/p150-oss-compat/blob/main/STAGE0.md) ・ `python -B -m unittest discover -v`

CPUで参照値を作成し、別プロセスで再生する。隣に p150-oss-compat を配置し、新しい出力先を指定する。

```sh
python -B ../p150-oss-compat/stage0.py create adamw ../references/local/adamw
```

[TT-XLAの再開試験](check_saved_restart.py) で固定勾配を4回適用した。重みと両モーメントはCPU比で相対L2が最大7.78×10⁻⁸未満。2更新後に保存し、別プロセスで再開した3・4更新目は連続実行と完全一致した。更新番号とバイアス補正係数はホストで管理する。[結果](stage0-ttsim.log)

優先順 5/16　[全体計画](https://github.com/Eureka-COM/p150-oss-compat#roadmap) ・ [移植元とライセンス](https://github.com/Eureka-COM/p150-oss-compat/blob/main/AMD.md)

## 初期のTT-XLA試験

固定勾配の4更新で重み・一次・二次モーメントをCPUと比較。最大8×10⁻⁸未満。2更新目のメモリ保存から復元した3テンソルは連続実行と完全一致。

TT-XLAでの小規模試験。数値誤差は特記がなければCPU参照値に対する相対L2。実機の性能や全機能の互換性は未判定。

[adamw-1797204498.log](adamw-1797204498.log)

## 初期のTT-XLA試験の再実行

Windowsのコマンドプロンプトで既設のWSL2と [統合環境](https://github.com/Eureka-COM/blackhole-p150-mosaic/tree/bc86a75d18abd5b00d921d1e4563ada58a73f688)、隣接する [実行スクリプト](https://github.com/Eureka-COM/p150-windows) を使う。

```bat
E:\projects\blackhole-p150\features\p150-windows\run.cmd adamw
```

## 実機での確認

p150a実機の到着後に、同じ固定入力・状態と比較表で回帰を確認する。

**◎の判定条件**　TT上の重みと両モーメント、ステップ、損失が連続実行と整合する。

## ライセンス

このリポジトリの自作コードには [Apache License, Version 2.0](LICENSE)（`Apache-2.0`）を適用する。第三者に由来するコード、係数、同梱物には元の著作権表示とライセンスが適用される。[出典・変更点・許諾文](THIRD_PARTY.md) と [Mojolearn の NOTICE](mojolearn-NOTICE) を参照。

Original code in this repository is licensed under the [Apache License, Version 2.0](LICENSE). Third-party material retains its respective license and copyright notices. See [THIRD_PARTY.md](THIRD_PARTY.md).
