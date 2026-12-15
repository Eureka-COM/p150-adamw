# 検証の履歴

README に載せていた回ごとの記録を、そのまま残しています。新しい回が上です。

第105〜107回のファイルは [evidence/](evidence/README.md) にあります。第104回までのファイルは直す前のカーネルでの記録なので、最新版から外しました。下のリンクは、外す前のコミットに固定したリンクで開けます。外す前の全体はタグ [`history-before-cleanup`](https://github.com/Eureka-COM/p150-adamw/tree/history-before-cleanup) で見られます。

`p150-oss-compat`、`p150-pytorch`、`p150-windows`、`p150-huggingface`、`blackhole-p150-mosaic` へのリンクは非公開のリポジトリなので、外部の方は開けません。

[第107回　全入力読み戻しとモデル依存記録・別プロセス再開](evidence/RESULT107.md) ・ [転送台帳](evidence/transfers107.tsv) ・ [照合結果](evidence/audit107.log)

[第106回　独立監査とβ₁=0.25でのG3第2更新](evidence/RESULT106.md) ・ [反例と修正](evidence/REVIEW106.md) ・ [新規試験528件](evidence/challenge106.tsv)

[第105回　β₁境界と符号付きゼロの反例・修正候補](evidence/RESULT105.md) ・ [全384件の比較](evidence/boundary105.tsv)

[AdamW 11　独立監査の結果](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/RESULT104.md) ・ [指摘と反証](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/AUDIT104.md) ・ [G3の比較位置とハッシュ](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/ranges104.tsv)

[AdamW 02〜10　境界値13ケース・100更新と再開](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/RESULT103.md) ・ [差の記録](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/audit103.log) ・ [条件](evidence/BATCH103.md)

[AdamW 01　ゼロ勾配とモーメントの減衰](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/RESULT102.md) ・ [252件の照合表](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/zero102.tsv) ・ [事前条件](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/ZERO102.md)

[第24回　1チップの第11更新](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/linked24.log)　CPU併用、MSE 0.9154321551322937。TT勾配199,976語、更新後の3状態599,928語が一致した。第4更新から保存状態の連鎖を再検算した。

[第23回　1チップで第10更新までを再検算](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/LINKED23.md) ・ [第9・10更新](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/linked23.log)

[第22回　全21勾配を経由した更新の再検算](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/LINKED22.md) ・ [連続記録](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/linked22.log) ・ [CPU基準100件](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/cpu22.log)

[第21回　順伝播から7テンソルを引き継ぎ第4更新まで照合](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/LINKED21.md) ・ [実行記録](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/linked21.log)

[第20回　更新済みの状態を第3回まで接続](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/LIVE20.md) ・ [全21組の比較](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/live20.log)

[第19回　全勾配から初回更新・平方根の切り分け](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/STEP_FROM_TT.md) ・ [21組の照合](evidence/step19.log) ・ [平方根](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/root19.log)

[第16回　実勾配で100更新と別プロセス再開](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/TWO_STEPS.md) ・ [更新別ログ](evidence/series16.log)

[第15回　1層の実勾配を使った初回更新](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/G3_UPDATE.md) ・ [固定入力](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/series15.log) ・ [順伝播からの1更新](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/hybrid_step15.log)

[第14回　AdamW単体の100更新・50＋50更新のビット照合](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/MOJO_UPDATE.md) ・ [単体結果](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/series14.log) ・ [各更新の記録](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/sequence.log)

## 第5回の検証

[結果](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/series5.log) ・ [実装](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/batch_restart.py) ・ Windowsの p150-windows で `study.cmd adamw-batches`

異なる4バッチで小型線形層を学習。標準eps=1e-8。TT上に重み・バイアスと両モーメントを保持し、ステップとバッチ位置はホスト管理。CPUと4更新を照合し、相対L2は損失0.071%未満（上限1%）、重みと状態0.338%未満（上限2%）。2更新後に別プロセスから再開し、後半の損失・重み・両モーメント・step・次バッチ位置が20/20完全一致。再開試験の対象は同じ環境の固定入力。

## 第3回の検証

[Qwen2のeps=1e-8](https://github.com/Eureka-COM/p150-huggingface/blob/359a9f55bac2c11584ebfba0533d29fcd4de74c8/standard_restart.py) でAdamWを変更せず、キーのバイアスの中心化とsoftmaxの計算分解を採用。[保存済みG5の結果](https://github.com/Eureka-COM/p150-huggingface/blob/359a9f55bac2c11584ebfba0533d29fcd4de74c8/series3.log) はCPU比較132/132、連続実行と別プロセスの再開で158/158完全一致。学習率0.0005、foreach=False、fused=False、長さ32、1層の2シード。TTとCPUの初回バイアス勾配の符号差は0/64、2更新目は1/64。元のTT経路での差は残る。Windowsのp150-windowsから `study.cmd standard` で実行する。

## 第2回の検証

**別プロセスでTP4の12更新が完全一致。標準epsで最大絶対差9.94×10⁻⁴**　[結果の抜粋](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/series2.log) ・ [全体の定量評価](https://github.com/Eureka-COM/p150-oss-compat/blob/main/PROGRESS.md)

[保存順の独立検査](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/check_sampler.py) は保存先の mosaic ディレクトリを引数に取り、WSLのTT-NN用Pythonで実行する。2個と13個の保存点について、合成データの次の位置・乱数状態・目標値・損失を再生。対象は[MosaicBlock](https://github.com/Eureka-COM/p150-pytorch/blob/main/mosaic_train.py)。乱数はホスト側の専用生成器。一般のデータローダーとドロップアウトは対象外。Qwen2の標準epsは調査継続。

[Windowsの実行フォルダ](https://github.com/Eureka-COM/p150-windows) から `study.cmd mosaic1` ・ `study.cmd mosaic4`。対象はBlackholeシミュレーター。

## 保存した入力による検証

[全体の結果と環境の準備](https://github.com/Eureka-COM/p150-oss-compat/blob/main/STAGE0.md) ・ `python -B -m unittest discover -v`

CPUで参照値を作成し、別プロセスで再生する。隣に p150-oss-compat を配置し、新しい出力先を指定する。

```sh
python -B ../p150-oss-compat/stage0.py create adamw ../references/local/adamw
```

[TT-XLAの再開試験](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/check_saved_restart.py) で固定勾配を4回適用した。重みと両モーメントはCPU比で相対L2が最大7.78×10⁻⁸未満。2更新後に保存し、別プロセスで再開した3・4更新目は連続実行と完全一致した。更新番号とバイアス補正係数はホストで管理する。[結果](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/stage0-ttsim.log)

優先順 5/16　[全体計画](https://github.com/Eureka-COM/p150-oss-compat#roadmap) ・ [移植元とライセンス](https://github.com/Eureka-COM/p150-oss-compat/blob/main/AMD.md)

## 初期のTT-XLA試験

固定勾配の4更新で重み・一次・二次モーメントをCPUと比較。最大8×10⁻⁸未満。2更新目のメモリ保存から復元した3テンソルは連続実行と完全一致。

TT-XLAでの小規模試験。数値誤差は特記がなければCPU参照値に対する相対L2。実機の性能や全機能の互換性は未判定。

[adamw-1797204498.log](https://github.com/Eureka-COM/p150-adamw/blob/ada278d886243e6163ad8eebe6fea2a6b1b8e4d1/adamw-1797204498.log)

## 初期のTT-XLA試験の再実行

Windowsのコマンドプロンプトで既設のWSL2と [統合環境](https://github.com/Eureka-COM/blackhole-p150-mosaic/tree/bc86a75d18abd5b00d921d1e4563ada58a73f688)、隣接する [実行スクリプト](https://github.com/Eureka-COM/p150-windows) を使う。

```bat
E:\projects\blackhole-p150\features\p150-windows\run.cmd adamw
```

