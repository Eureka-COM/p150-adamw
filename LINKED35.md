# 第35回　TTで射影を結合した初回の更新

[第34回](LINKED34.md)からの続き。固定WSLのCPU参照と1チップのBlackhole ttsimで、G3先頭1層・64トークンのFP32を照合した。CPUでの比較、演算、再配置、保存が残る。

|試験|確認範囲|比較結果|
|---|---|---|
|[TTでの射影の分割・結合](projection35.log)|初期値から第1更新|両メモリの16,384語からFFNまで接続。勾配21組199,976語、更新3状態599,928語一致|
|[TTでマスク生成](mask35.log)|初期値から第3更新|各回5ファイル一致。射影結合を加える前の経路|
|[TT平方根・べき乗・補間](linked35.log)|初期値から第8更新と、別に第10から再開して第16更新まで|各回5ファイル一致。2区間は独立|
|[従来経路](linked35.log)|CPU平方根併用で第30更新まで|第3〜30更新の各15配列950,785語を4分割のCPU参照と照合。第30更新のMSEは0.5079076886177063|

最初の経路は [grid_chain.py](grid_chain.py) と [監査](audit_grid_chain.py) の両方に --device-root --device-power --device-shift --device-mask --device-projection を指定する。監査では進行中の確定区間に --prefix を使う。初回のforward、front、read、back、resultは以前の記録とファイル単位でも一致。10回通した判定には残り9回の照合が必要。
