# 第14回　AdamWの演算順と再開を1チップで検証

[TT-NN実装](mojo_update.py) ・ [SoftFloat版](mojo_update_reference.c) ・ [照合結果](series14.log) ・ [全更新](sequence.log) ・ [ログ検査](audit_sequence.py)

## 何を確認したか

Blackhole ttsim 1枚、FP32の32×32タイル。1,024要素それぞれで重み w と一次・二次モーメント m, v をTT上に持ち、勾配の位置を毎回7要素ずつ循環移動。β₁=0.9、β₂=0.99、学習率0.0005、減衰0.01、ε=10⁻⁶。勾配列とステップ係数はCPUで生成し、状態の更新はTTで実行した。勾配は合成値で、モデル本体・逆伝播・乱数生成器の再開は含まない。

|試験|照合した状態 w, m, v|中間演算等を含む8項目|
|---|---:|---:|
|100更新連続|307,200/307,200|819,200/819,200|
|50更新で終了し別プロセスで残り50更新|307,200/307,200|819,200/819,200|
|うち復元後の51～100更新|153,600/153,600|409,600/409,600|

全項目は m、v、√v、バイアス補正後の平方根、ε加算後の分母、商、更新後の重み、同じ計算で元の重みを0とした対照。比較はFP32表現。単独プロセスと分割実行の両方で同じSoftFloat参照値を毎回検証。分割実行の保存値はTTから読み戻した。形式は固定ヘッダ、完了数50、次位置51、w・m・vの順に各1,024語のビッグエンディアン。復元時に参照状態と全バイトを照合し、保存値からTTに転送、読出しも照合した。参照計算で1～50をCPU再生するが、復元する値は保存ファイルから取得する。汎用のチェックポイント形式ではない。負例は破損、切り詰め、余剰、次位置ずれ、配列入替え、記録脱落など。

## 比較先が変わると何が起きるか

独立した t=1 と t=51 の合成状態でも比較した。後者は上の連続試験とは別の入力。各試験1,024要素。

- 初回 g=1 で旧G3式の m は 3dcccccd、v は 3c23d70a。βをFP32化してから1から引くと 3dccccd0、3c23d700。旧式はこの参照値に対し初回m、vとも1件だけ一致。旧式自体の正誤を意味しない。
- t=51 は通常の tt.mac で m が978件、重みが全件一致した。重みを0とした対照は981件。補正積和を使うと8項目すべて全件一致。平方根と除算の補正をもう1回加えてもこの2タイルでは変化なし。連続試験は1回の補正を採用した。
- WSL CPU版PyTorch 2.11.0+cpuのベクトル平方根を使うと、SoftFloatとの一致は初回861件、t=51 は824件。通常重みの出力は両方全件、重み0の対照は909件と866件。初回の先頭は sqrt(0x3c23d700) が 3dccccc7、SoftFloat は 3dccccc6。CPU参照の平方根はFP64経由でFP32化し、下記の全語を独立検算した。torch.optim.AdamW やCUDAの測定値ではない。
- ゼロ勾配かつ v=0 の際、平方根の補正に使う逆数で非有限値が発生した。ゼロに限って補正の入力を1に置き換えてから元のゼロを返す。通常範囲を外れる指数や非正規化数の一般解は残る。

## 根拠と再現

[Mojolearn の係数](https://github.com/mojolearn/mojolearn/blob/a115eb634e4c69b5a79dfad44435f607a2261ad6/src/training/checks/optimizer.mojo#L1874-L1894)と[更新順](https://github.com/mojolearn/mojolearn/blob/a115eb634e4c69b5a79dfad44435f607a2261ad6/src/training/checks/optimizer.mojo#L764-L799)を固定。Copyright 2026 Andrew Hendel。[Apache-2.0](mojolearn-LICENSE) ・ [NOTICE](mojolearn-NOTICE)。上流のMojoバイナリは実行・再配布していない。

[隣のp150-kernelsの固定版](https://github.com/Eureka-COM/p150-kernels/blob/fc1701c93fa8599e290fe42c1efcfdc4c7ca8942/FP32.md)に記載したBerkeley SoftFloat 3eを使用。C版で係数8語、各要素の入力4語と出力8語を独立計算し、更新ごとにビッグエンディアンの[SHA-256](sequence.sha256)を固定。TT側で照合に使うCPU版の各更新がこのハッシュと一致することを先に検査する。ログには最初の不一致位置と両方のビット表現を残す。

features に p150-adamw と p150-kernels を並べる。最初の行は保存済み記録のみ、次はCPUでの独立再生成。最後は既存WSL環境で実行する。

```bash
python3 -B p150-adamw/audit_sequence.py p150-adamw/sequence.log
OMP_NUM_THREADS=1 python3 -B p150-adamw/mojo_update.py --softfloat "$SOFTFLOAT"
bash p150-adamw/run_mojo_update.sh
```
