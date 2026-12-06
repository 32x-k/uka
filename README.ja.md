# uka（宇迦）

英語版は [README.md](README.md) を参照してください。  
uka は **AMD Strix Halo（`gfx1151` UMA）** および **RDNA 4（`gfx1201`）** 環境を念頭に設計した、外部ライブラリ非依存の C++23 + Native HIP LLM/VLM 推論エンジンです。外部の推論・BLAS・HTTP・JSON・SYCL ライブラリは不要で、GGUF / EXL3 の両形式で厳密ロスレスに推論できます。

## 対応モデル
- **125B MoE（`Vemloir-125B-EXL3-4.05bpw-H8` / `Qwen3.8-Flash-Next-EXL3-2.18bpw` / `Qwen3.8-Flash-Next-UD-Q4_K_XL`）**：48 層（36 GDN + 12 QSA）、512 エキスパート top-10、Hyper-Connections、PLE（GGUF / EXL3 + Native `NG8` PLE）
- **35B MoE（`Qwen4-35B-A3B-UD-Q4_K_M`）**：GGUF（R9700 単機・全エキスパート常駐）

## 開発・検証環境
- **Primary GPU**: AMD Radeon AI PRO R9700（`gfx1201` / RDNA 4、32 GiB GDDR6、OCuLink 約 7.2 GB/s）
- **Helper / UMA GPU**: AMD Radeon 8060S（Strix Halo / `gfx1151` / RDNA 3.5、96 GiB UMA でのゼロコピー Cold Expert 実行）

## 実測ベンチマーク

### EXL3（R9700 + 8060S）

#### メイン構成：`Vemloir-125B-EXL3-4.05bpw-H8` + Native `NG8` PLE

| 項目 | 速度・レイテンシ |
| :--- | :--- |
| **短〜中コンテキスト Speculative Decode**（4bpw EVICT LUT、256/256 一致） | EN **58.49** / JP **50.14** / CODE **68.65** / 平均 **59.09 tok/s** |
| **4K / 16K Prefill**（mixed-rate grouped WMMA） | **802.1 / 761.4 tok/s** |
| **32K / 64K / 128K 長文**（`hot=180`、`--kv-int8`、Tree-8） | Prefill **643.6 / 641.7 / 637.6** · Decode **45.25 / 45.08 / 44.32 tok/s** |
| **256K 超長文**（`262,144` 上限、`hot=160`、`--kv-int8`、Tree-8） | Prefill **625.9 tok/s** · Decode **36.17 tok/s**（VRAM 29.53 GiB） |

#### `Qwen3.8-Flash-Next-EXL3-2.18bpw` および共通最適化

| 項目 | 速度・レイテンシ |
| :--- | :--- |
| **Dual-GPU 全層 HIP Graph**（Plain M=1） | Plain Decode **45+ tok/s**（ホスト同期 49 → 1 回/tok、GraphLaunch 193 → 2 回/tok） |
| **DForkTree + EVICT 適応ツリー**（厳密ロスレス） | 8 プロンプト平均 **70.6〜72.5 tok/s**、コードリファクタ **93 tok/s**、64K Decode **+3.73%** |
| **16K Plain Prefill**（`UKA_PF_CASCADE_CHUNKS=2`、3 回の中央値） | **1,130.1 tok/s** |
| **O(N log N) BPE トークナイザ**（16K / 32K / 128K） | **12.7 ms**（2,680×） / **38.9 ms**（4,793×） / **218.7 ms**（0.22 秒、約 14,000×） |
| **O_DIRECT モデルローダ**（`UKA_DIRECT_LOAD=1`、コールド） | **29.4 秒**（93.2 秒から **3.17×** 高速化） |
| **QSA Indexer Wave32 Shuffle** | Decode Top-K **-40.8%**、32K Plain Decode **+3.6%** |

`main@35da359` の `strata-bench` 生成ベンチマーク（`Qwen3.8-Flash-Next-EXL3-2.18bpw`）は、`--tree-spec 8`、`UKA_PF_CASCADE_CHUNKS=2`、`--hot-experts 320` で実行しました。

| コンテキスト | TTFT | Prefill（エンジン計測） | Decode（クライアント計測） |
| :--- | ---: | ---: | ---: |
| 32K | 37.00 s | 853.2 tok/s | 80.64 tok/s |
| 64K | 74.45 s | 861.1 tok/s | 75.70 tok/s |
| 128K | 148.70 s | 864.2 tok/s | 66.14 tok/s |

`UKA_PREFIX_CHECKPOINT=1` による完全一致プレフィックスのリカレント状態復元は厳密ロスレスです。2 ターン目のウォーム TTFT は、16K で **601.9 ms**（コールド比 **33.01×**）、64K で **1,276.8 ms**（**63.22×**）でした。

### GGUF（`Qwen3.8-Flash-Next-UD-Q4_K_XL`、`--kv-int8`）

| 項目 | 速度・レイテンシ |
| :--- | :--- |
| **モデルロード**（125B、ウォームキャッシュ） | **11.9〜12.3 秒** |
| **2K Prefill**（未見テキスト） | **1,584.5 tok/s**（1.29 秒） |
| **8K Prefill**（未見テキスト） | **1,698.4 tok/s**（4.82 秒） |
| **16K Prefill**（未見テキスト、INT8 / FP16 KV） | **1,649.9 / 1,621.9 tok/s**（9.93 / 10.10 秒） |
| **36K Prefill**（未見テキスト、`--hot-experts 155`） | **1,405.0 tok/s**（26.24 秒） |
| **128K Prefill**（未見テキスト、`--hot-experts 150`） | **655.8 tok/s**（199.9 秒） |
| **128K Base Decode**（`--hot-experts 150`） | **31.79 tok/s** |
| **短文 Base Decode**（未見 Rust / 日本語） | **49.74 / 47.90 tok/s** |
| **短文 MTP Decode**（未見 Rust） | **69.42 tok/s** |
| **短文 DFlash2 Decode**（Rust Burst-15 / 日本語 `--ban-zh`） | **61.71 / 58.98 tok/s** |
| **Vision Encode**（`1414×2000 → 640×896`、560 トークン） | **621.6 ms** |

### Qwen4-35B-A3B（`UD-Q4_K_M`、R9700 単機・全エキスパート常駐）

| 項目 | 速度・レイテンシ |
| :--- | :--- |
| **4K / 16K Prefill**（未使用 D2H 削除後） | **976.7 / 971.1 tok/s** |
| **Plain Decode** | **94.6 tok/s** |
| **DFlash2 Adaptive Tree**（`P3` 重み再利用＋`P3-C` GDN Commit、256/256 一致） | **122.92 tok/s**（EN）＋ **`P3-C` 中央値 +5.22%**（+1.55〜+11.95 tok/s） |

### マルチセッションバッチ & Native AMD Runtime（単体ベンチ）

| 項目 | 速度・レイテンシ |
| :--- | :--- |
| **マルチセッション（`B=4`、125B EXL3）** | Plain **77.32 tok/s**（+65.3%）· HTTP E2E **61.89 tok/s**（完全一致） |
| **Native AMD Runtime P2（HCQ、HIP/ROCr 依存 0）** | CPU 投入 **0.36 / 0.44 µs** · 8060S E2E **8.34 µs**（HIP prebuilt graph 比 **2.3×**） |
| **Native AMD Runtime P3（Cross-GPU SDMA 16 KiB、依存 0）** | 8060S → R9700 **30.10 µs**（HIP 57.35 µs 比 **1.91×**、6/6 SHA-256 一致） |

## 技術概要
- **デュアル GPU 異種 MoE 実行**：Hot Expert を R9700 VRAM に層別常駐させ、Cold Expert を Strix Halo（8060S）UMA 上で並列実行することで、推論時の OCuLink 重み転送をゼロにします。
- **EXL3 対応（`--exl3`）と高速モデルロード**：`2〜8 bpw` 混合 EXL3（`Vemloir-125B-EXL3-4.05bpw-H8` / `Qwen3.8-Flash-Next-EXL3-2.18bpw`）に対応。GGUF 並列ロード（ウォームキャッシュ約 11.9 秒）に加え、`O_DIRECT` モデルローダ（`UKA_DIRECT_LOAD=1`）でコールドロードを 93.2 秒から 29.4 秒へ 3.17 倍高速化します。
- **Native EXL3 `NG8` PLE**：`ngram_embedding-*.safetensors` を自動検出し、`UKA_PLE_BACKEND`（`async_io_uring` / `buffered_pread` / `mmap` / `resident_RAM`、Vemloir NG8 は約 48.3 GiB）と `UKA_PLE_CACHE_GIB`（既定 64 MiB）で LRU ストリーミング制御します（`UKA_PLE_SOURCE=gguf` で GGUF 切替可）。
- **Dual-GPU 全層 HIP Graph（Plain M=1）**：ホスト同期を 49 → 1 回/tok、GraphLaunch を 193 → 2 回/tok へ削減し、Plain Decode で 45+ tok/s を達成します。
- **DForkTree + EVICT 適応ツリー**：EMA なしの 0〜128K 静的 LUT と confidence から `N ∈ {2,4,6,8}` を動的選択する厳密ロスレス投機デコード（opt-in の `UKA_TREE_SEQUOIA=1`・レジスタ保持 GDN Commit にも対応）。
- **MTP（`--mtp`）と日本語/CJK 向け DFlash2（`--dflash2`）**：100% R9700 常駐・HIP Graph 化の厳密ロスレス MTP と、`cjk64k` 語彙（170 MiB）・75 カーネル HIP Graph・適応 Burst-15 検証（`T ∈ {2,3,4,6,8,12,16}`）を備えた DFlash2 を利用できます。
- **16K Prefill 高速化と RDNA 4 / RDNA 3.5 カーネル**：2-Stage WMMA Chunkwise WY GDN、`64×64` Grouped MoE WMMA、ベクトル化 FlashAttention-2 に加え、gfx1151 8060S cold MoE 最適化（+28.1%）、UMA 1 回転送（+4.35%）、R9700 FP8 Dense 64 行重み再利用（+13.9%）、R9700 MoE 重み再利用（+0.9%）を実装。
- **QSA Indexer Wave32 Shuffle と GDN Decode Fuse**：Wave32 Shuffle で Decode Top-K を -40.8%、32K Plain Decode を +3.6% 高速化し、`UKA_GDN_DECODE_FUSE=1 UKA_GDN_DECODE_FUSE_IO=1` に対応。
- **EXL3 既定最適化**：`UKA_PF_GEMM_V5`, `UKA_GDN_DECODE_FUSE_IO`, `UKA_TREE_EVICT`, `UKA_TREE_EVICT_COMPACT`, `UKA_TREE_EVICT_ALLOW_N1`, `UKA_TREE_SELECTOR`, `UKA_RDNA4_NT_WEIGHTS`, `UKA_RDNA4_NT_QSA_KV`, `UKA_PF_CASCADE_CHUNKS=2`（`0|1|off|false` で無効化可）。
- **O(N log N) 高速 BPE トークナイザ**：16K を 12.7 ms（2,680 倍）、32K を 38.9 ms（4,793 倍）、128K を 218.7 ms（約 14,000 倍）で処理。
- **INT8 KV キャッシュ（`--kv-int8`）**：32 要素ブロック対称 INT8 KV + raw INT8 LDS + `__builtin_amdgcn_sudot4` FlashDecoding で 128K KV の VRAM を 3.00 GiB → 1.59 GiB へ半減。
- **Native HIP Vision エンコーダ（`--mmproj` / `--image`）**：27 層 Qwen3-VL ViT + 2D Vision RoPE + 2×2 Spatial Patch Merger（`450.5 MiB UKA_Q8`）、PPM ネイティブ・PNG/JPEG/WebP（`ffmpeg`）・OpenAI `image_url`（base64 データ URI のみ）対応。
- **OpenAI 互換 HTTP/SSE サーバー（`--serve`）**：Raw POSIX ソケット（既定 `127.0.0.1`、`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`、SSE、`SIGINT`/`SIGTERM` 安全終了）、Tool Calling（`tools` / `tool_calls`）、`reasoning_content` 分離、`B=1..4` 同時バッチ、thinking-off、最終 SSE チャンク `timings` + `usage`（`include_usage=true`）、中国語フィルタ（`--ban-zh` / `--ban-zh-hard` / `--ban-zh-jis2013`）、サンプリング制御、完全一致 Radix Prefix Cache（`UKA_PREFIX_CHECKPOINT=1`）。
- **オフライン Expert 配置評価**：無効時オーバーヘッドゼロの `--expert-trace <csv>` と `tools/expert_oracle.py`。

## 導入方法

ROCm（`/opt/rocm/bin/hipcc`）、CMake、Ninja、OpenSSL の開発ライブラリを備えた環境で次のコマンドを実行してビルドします。

```bash
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc
cmake --build build -j16
```

## 使用方法

### 1. OpenAI 互換チャット + Vision サーバー（DFlash2 + 日本語フィルタ + 128K INT8 KV）

```bash
./build/uka \
  --model /path/to/models/UD-Q4_K_XL \
  --mmproj /path/to/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  --dflash2 /path/to/models/dflash2 --dflash2-drafts 15 \
  --ban-zh --kv-int8 --hot-experts 150 --max-seq 131072 \
  --serve 127.0.0.1:8080
```

HTTP バッチングは `--max-batch-size 4`（または `UKA_HTTP_MAX_BATCH=4`。1〜4、既定 1）で有効化します。1 では従来どおり直列の単一リクエストサーバーです。バッチング有効時も、同時実行が 1 件だけのリクエストは従来の単一リクエスト decode 経路（speculative decoding 有効時も同じ）を使います。同時実行される greedy な EXL3/INT8-KV リクエストは独立スロットへ prefill され、`forward_batch_plain` でまとめて decode されます。host sampling が必要なリクエストはバッチせず直列化するため、sampling パラメータはリクエストごとに独立して正確に保たれます。

### 2. EXL3 + DForkTree + EVICT 適応ツリー推論

```bash
UKA_DIRECT_LOAD=1 UKA_GDN_DECODE_FUSE=1 UKA_GDN_DECODE_FUSE_IO=1 \
UKA_TREE_SPEC=1 UKA_TREE_NODES=8 UKA_TREE_EVICT=1 UKA_TREE_EVICT_COMPACT=1 \
./build/uka \
  --exl3 /path/to/Qwen3.8-Flash-Next-exl3 \
  --kv-int8 --max-seq 131072 \
  --prompt "日本の四季について教えてください。" --max-tokens 256
```

### 3. Vision CLI 推論

```bash
./build/uka \
  --model /path/to/models/UD-Q4_K_XL \
  --mmproj /path/to/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  --image /path/to/image.jpg \
  --dflash2 /path/to/models/dflash2 --ban-zh --kv-int8 --hot-experts 150 \
  --prompt "この画像の内容を日本語で説明してください。" --max-tokens 256
```

### 4. Expert Routing プロファイラとオフライン評価

```bash
./build/uka --no-save-profile --kv-int8 --hot-experts 155 --max-tokens 256 \
  --expert-trace trace.csv --prompt "日本の四季について教えてください。"
python3 tools/expert_oracle.py --trace trace.csv --overlap 0.0
```

### 5. プレフィックスチェックポイントの永続化

HTTP サーバーの起動時に `UKA_PREFIX_DISK_DIR` を設定すると、NVMe に
チェックポイントを保存できます。同時に動くサーバーごとに専用の
ディレクトリを指定してください。容量は `UKA_PREFIX_DISK_MAX_GB` で
GiB 単位で指定します。既定値は 32 で、0 にすると無効になります。
整列済みチェックポイントは RAM からの退避時に、リクエストに
`checkpoint_key` を指定した場合は prefill の直後に保存します。
ディスクからの復元は、既定の繰り返しペナルティを使う貪欲デコードの
テキストリクエストに対応します。

サーバーの起動時にモデルとトークナイザの識別情報を計算し、保存済みの
ファイルを索引に登録します。復元前にファイル全体を SHA-256 で照合し、
不一致があればほかのキャッシュまたはコールド prefill に切り替えます。


## 注意事項・免責

### ベンチマークで使用したドラフターモデルについて
- 本リポジトリには**推論エンジンのコードのみ**が含まれており、モデル本体およびドラフター重みは同梱していません。
- 一部の 125B Speculative Decoding ベンチマークでは、**未公開のカスタム学習済み DFlash2 ドラフター**を使用しています（公開 DFlash2 重みをベースに、125B ターゲット出力を用いた日本語・コード・一般文脈中心の追加蒸留を約 200K ステップ実施。公開 DFlash2 重み比で平均 **+5〜6% / 日本語 +6〜12%** 程度のスループット上乗せがあり、出力の 100% 厳密一致は変わりません）。
- 公開されている公式 DFlash2 重みを使用した場合、受理長や `tok/s` の数値は異なりますが、ターゲット出力の完全無劣化（lossless parity）は同様に保たれます。

### HTTP サーバーのセキュリティについて
- 内蔵 HTTP サーバー（`--server`）は**ローカル開発・信頼できる LAN 内での利用専用**です（デフォルトは `127.0.0.1` バインド、認証機能なし）。インターネットへ直接公開しないでください。

### ベンチマークスクリプト内の `gpu-run` について
- `scripts/` や `tools/` の一部スクリプトで使われている `gpu-run` は、ローカル環境用の GPU 排他ラッパーです。通常の環境では `gpu-run` を外して `./build/uka ...` や `ctest` を直接実行してください。

## ライセンス・帰属・参考文献
- **ライセンス**: [Apache License 2.0](LICENSE)
- **サードパーティ帰属表記**: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
- **参考論文・技術仕様**: [REFERENCES.md](REFERENCES.md)
