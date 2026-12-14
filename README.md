# p150a | AdamW

## 保存した入力による検証

[全体の結果と環境の準備](https://github.com/Eureka-COM/p150-oss-compat/blob/main/STAGE0.md) ・ `python -B -m unittest discover -v`

CPUで参照値を作成し、別プロセスで再生する。隣に p150-oss-compat を配置し、新しい出力先を指定する。

```sh
python -B ../p150-oss-compat/stage0.py create adamw ../references/local/adamw
```

[TT-XLAの再開試験](check_saved_restart.py) で固定勾配を4回適用した。重みと両モーメントはCPU比で相対L2が最大7.78×10⁻⁸未満。2更新後に保存し、別プロセスで再開した3・4更新目は連続実行と完全一致した。更新番号とバイアス補正係数はホストで管理する。[結果](stage0-ttsim.log)

優先順 5/16　[全体計画](https://github.com/Eureka-COM/p150-oss-compat#roadmap) ・ [移植元とライセンス](https://github.com/Eureka-COM/p150-oss-compat/blob/main/AMD.md)

## 今回の試験

固定勾配の4更新で重み・一次・二次モーメントをCPUと比較。最大8×10⁻⁸未満。2更新目のメモリ保存から復元した3テンソルは連続実行と完全一致。

TT-XLAでの小規模試験。数値誤差は特記がなければCPU参照値に対する相対L2。実機の性能や全機能の互換性は未判定。

[adamw-1797204498.log](adamw-1797204498.log)

## 再実行

Windowsのコマンドプロンプトで既設のWSL2と [統合環境](https://github.com/Eureka-COM/blackhole-p150-mosaic/tree/bc86a75d18abd5b00d921d1e4563ada58a73f688)、隣接する [実行スクリプト](https://github.com/Eureka-COM/p150-windows) を使う。

```bat
E:\projects\blackhole-p150\features\p150-windows\run.cmd adamw
```

## 次の作業

勾配をモデルから取得し、ファイルに保存して別プロセスで再開する。

**◎の判定条件**　TT上の重みと両モーメント、ステップ、損失が連続実行と整合する。現時点は部分検証。新規コードは非公開で外部へのライセンス付与なし。第三者のコードには各原著作権表示と許諾条件を適用する。
