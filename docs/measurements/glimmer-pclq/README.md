# Glimmer 1.5 30B PCLQ 実機計測

[BF16 境界の高速化、DFlash-2 と実行方式の比較](bf16.md) では、元の BF16 境界と同じ条件で生成 ID を検証した。以下は INT4 境界を使った従来の記録。

## INT4 境界

[ビルドと再現手順](../../GLIMMER_PCLQ.md) に従い、4.00 bpw の素の PCLQ 全52層とその Norm、INT4 版の Embedding と LM Head を使った。両版の tokenizer.json は SHA-256 が一致した。BF16 境界の原版との同等性や品質全般は検証していない。

## 集計

- [R9700](gfx1201.csv) と [全31試行](gfx1201-trials.csv)
- [8060S](gfx1151.csv) と [全8試行](gfx1151-trials.csv)
- [R9700 生成 ID 照合](gfx1201-parity.json) と [8060S 生成 ID 照合](gfx1151-parity.json)

バッチ1、チャンク1024、同一の反復入力、greedy 256 ID、プロファイラなし。初回グラフ構築を含む1ステップを除いた255回の HIP Graph 再生を Decode に計上した。TTFT はロードとトークン化を除き、最初の入力処理から最初の ID 選択まで。速度と TTFT は中央値、メモリは全試行の観測最大。20 ms 間隔の sysfs サンプリングは瞬間ピークを見逃し得る。8060S は専用 VRAM、GTT、HIP の4時点の最大を別記した。

R9700 は昇順10区間、降順8区間、昇順7区間、降順6区間。最大入力は 1,048,576 から生成256と予備1を引いた値。512K と最大長は各1回で、ばらつきは評価できない。8060S は 2K〜16K の昇順・降順。全反復で同じ入力長の生成 ID が一致した。性能差の有意性は検定していない。

## 照合と生成

Hybrid7 全416射影は 14,418,990,592 bytes。公式復号、復元整数、INT32 部分和、FP32 出力を変換時に検査した。両 GPU で各射影17行の WMMA と単行 GEMV をビット照合した。比較用 INT8 は同じ PCLQ 復元整数を使う。両 GPU で3プロンプトそれぞれの再実行・INT8 対照が 256/256 一致し、GPU 間でも一致した。入力は切り捨てなし。応答はすべて EOS に到達し、一致確認用には EOS 後も256 ID まで継続した。

|入力|入力 ID 数|最初の EOS（1始まり）|応答抜粋|
|---|---:|---:|---|
|英語|163|153|Ice floats because its hydrogen-bonded molecules form an open, tetrahedral crystal lattice that is less dense than liquid water.|
|日本語|175|129|日本の首都は**東京**です。名所の一つは、浅草にある**浅草寺**です。|
|コード|170|131|`def square(x):` … `return x * x`|

通常の EOS 停止でも R9700 で “The capital of France is Paris.” を生成（56 ID）。CPU fast 83/83、Glimmer graph / loader 2/2、両 GPU を使用した gpu-smoke 27/27、PCLQ 有効ビルドの Glimmer GPU 1/1。単独 GPU での初回 smoke はデュアル GPU 必須の KV offload が失敗（26/27）。両 GPU で再実行し解消した。

## ローカル実行記録

ログは uka の `.gpu-run/<ID>.log`、各試行は `build/pclq/{verify-r,verify-i,sweep-r,sweep-r2,sweep-i}`。CPU は `build/pclq/confirmed.log`。

|用途|ID|終了コード|
|---|---|---:|
|変換|eb00ec8b41f2a470b9599cb103f6dd07|0|
|R9700 Prefill 照合|0d135e5d426052dcf560d2d1fc22e6cd|0|
|通常生成|6df67cf7a948fe7731ad5c3f8ab721c2|0|
|R9700 生成照合|c25a9cb159d36bf78ec6a3c86d2f7894|0|
|両 GPU smoke|c8f8f640e25b68c1af3a1559865ee54e|0|
|R9700 最初の10試行|26f1ff1bce4036a6247700650a30ab70|1（下記）|
|R9700 残り21試行|4fd0346260eeef01dc54972e91741b59|0|
|8060S Prefill 照合|95431e7410eb056e4bd305611504ecc9|0|
|8060S 生成照合|e959eb6c2c86d9b6594d3c51deab224f|0|
|8060S 計測|2fbd4fd4b4c11acb840e24ccb6af73c9|0|

最大長の初回実行中に反復回数が変更された。初回の終了を待ち、旧スクリプトの次の排他作成先を予約して2回目の最大長を起動前に止めたため、親は FileExistsError で終了した。子の終了コード0を確認した後にのみ書く10行を、個別ログの時間・入力長・256 ID のダイジェストに照らして検証し、別ディレクトリで再開した。失敗した推論や未完の試行は集計していない。
