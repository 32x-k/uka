# uka（宇迦）

英語版は [README.md](README.md) を参照してください。  
uka は **AMD Strix Halo（`gfx1151` UMA）** および **RDNA 4（`gfx1201`）** 環境を念頭に設計した、最小依存の C++23 + Native HIP LLM/VLM 推論エンジンです。ビルドには ROCm、OpenSSL Crypto、json-c、libLLVM を使います。外部の推論・BLAS・HTTP・SYCL ライブラリは不要です。GGUF、EXL3、MIX1 に対応します。

## 対応モデル
- **125B MoE（`Vemloir-125B-EXL3-4.05bpw-H8` / `Qwen3.8-Flash-Next-EXL3-2.18bpw` / `Qwen3.8-Flash-Next-UD-Q4_K_XL`）**：48 層（36 GDN + 12 QSA）、512 エキスパート top-10、Hyper-Connections、PLE（GGUF / EXL3 + Native `NG8` PLE）
- **35B MoE** は GGUF（`Qwen4-35B-A3B-UD-Q4_K_M`）と MIX1（`Qwen4-35B-A3B-mix-xl.mix`）に対応し、全エキスパートを R9700 単機に常駐させます。

## 開発・検証環境
- **Primary GPU**: AMD Radeon AI PRO R9700（`gfx1201` / RDNA 4、32 GiB GDDR6、OCuLink 約 7.2 GB/s）
- **Helper / UMA GPU**: AMD Radeon 8060S（Strix Halo / `gfx1151` / RDNA 3.5、96 GiB UMA でのゼロコピー Cold Expert 実行）

## 実測ベンチマーク

厳密ロスレス投機デコード有効時の平均スループットです（256 / 256 生成トークン完全一致）。長文（32K〜256K）・プロンプト別・マルチセッション（`B=4`）・トークナイザ／ローダ・Native AMD Runtime 単体ベンチの詳細は [docs/BENCHMARKS.md](docs/BENCHMARKS.md) を参照してください。

| モデル（量子化） | 構成 | Prefill 16K (tok/s) | Decode 平均 (tok/s) |
| :--- | :--- | ---: | ---: |
| **`Vemloir-125B-EXL3-4.05bpw-H8`** + Native `NG8` PLE | R9700 + 8060S | **761.4** | **59.1** |
| **`Qwen3.8-Flash-Next-EXL3-2.18bpw`** | R9700 + 8060S | **1,094.8** | **71.5** |
| **`Qwen3.8-Flash-Next-UD-Q4_K_XL`** (GGUF) | R9700 + 8060S | **1,649.9** | **60.3** |
| **`Qwen4-35B-A3B-UD-Q4_K_M`** (GGUF) | R9700 単機 | **971.1** | **122.9** |

## 技術概要
- **デュアル GPU 異種 MoE 実行**：Hot Expert を R9700 VRAM に層別常駐させ、Cold Expert を Strix Halo（8060S）UMA 上で並列実行することで、推論時の OCuLink 重み転送をゼロにします。
- **EXL3 対応（`--exl3`）と高速モデルロード**：`2〜8 bpw` 混合 EXL3（`Vemloir-125B-EXL3-4.05bpw-H8` / `Qwen3.8-Flash-Next-EXL3-2.18bpw`）に対応。GGUF 並列ロード（ウォームキャッシュ約 11.9 秒）に加え、`O_DIRECT` モデルローダ（`UKA_DIRECT_LOAD=1`）でコールドロードを 93.2 秒から 29.4 秒へ 3.17 倍高速化します。
- **Native EXL3 `NG8` PLE**：`ngram_embedding-*.safetensors` を自動検出し、`UKA_PLE_BACKEND`（`async_io_uring` / `buffered_pread` / `mmap` / `resident_RAM`、Vemloir NG8 は約 48.3 GiB）と `UKA_PLE_CACHE_GIB`（既定 64 MiB）で LRU ストリーミング制御します（`UKA_PLE_SOURCE=gguf` で GGUF 切替可）。
- **Dual-GPU 全層 HIP Graph（Plain M=1）**：ホスト同期を 49 → 1 回/tok、GraphLaunch を 193 → 2 回/tok へ削減し、Plain Decode で 45+ tok/s を達成します。
- **DForkTree + EVICT 適応ツリー** は静的な参照表と現在の信頼度からツリーの大きさを選びます。候補はモデルと設定により異なります。`UKA_TREE_SEQUOIA=1` で Sequoia を有効にできます。
- **MTP（`--mtp`）と DFlash2（`--dflash2`）**：100% R9700 常駐・HIP Graph 化の厳密ロスレス MTP と、外部の並列ブロック拡散ドラフターチェックポイント（重み非同梱）に対応する DFlash2 実行経路（75 カーネル HIP Graph・オプションのサブセット語彙ロード・適応 Burst-15 検証 `T ∈ {2,3,4,6,8,12,16}`）を備えます。
  - MIX1 35B で外部 Q8_0 NextN を使う場合、既定でルーティング対象の専門家重みとドラフト用の出力ヘッドをロード時に Q4_0 に変換します。出力ヘッドが 131,072 行の場合は 512 MiB 節約できます。`UKA_MTP_Q4=0` で従来の Q8_0 に戻せます。検証側の重みは変わりません。
- **16K Prefill 高速化と RDNA 4 / RDNA 3.5 カーネル**：2-Stage WMMA Chunkwise WY GDN、`64×64` Grouped MoE WMMA、ベクトル化 FlashAttention-2 に加え、gfx1151 8060S cold MoE 最適化（+28.1%）、UMA 1 回転送（+4.35%）、R9700 FP8 Dense 64 行重み再利用（+13.9%）、R9700 MoE 重み再利用（+0.9%）を実装。
- **QSA Indexer Wave32 Shuffle と GDN Decode Fuse**：Wave32 Shuffle で Decode Top-K を -40.8%、32K Plain Decode を +3.6% 高速化し、`UKA_GDN_DECODE_FUSE=1 UKA_GDN_DECODE_FUSE_IO=1` に対応。
- **EXL3 既定最適化**：`UKA_PF_GEMM_V5`, `UKA_GDN_DECODE_FUSE_IO`, `UKA_TREE_EVICT`, `UKA_TREE_EVICT_COMPACT`, `UKA_TREE_EVICT_ALLOW_N1`, `UKA_TREE_SELECTOR`, `UKA_RDNA4_NT_WEIGHTS`, `UKA_RDNA4_NT_QSA_KV`, `UKA_PF_CASCADE_CHUNKS=2`（`0|1|off|false` で無効化可）。
- **O(N log N) 高速 BPE トークナイザ**：16K を 12.7 ms（2,680 倍）、32K を 38.9 ms（4,793 倍）、128K を 218.7 ms（約 14,000 倍）で処理。
- **INT8 KV キャッシュ（`--kv-int8`）**：32 要素ブロック対称 INT8 KV + raw INT8 LDS + `__builtin_amdgcn_sudot4` FlashDecoding で 128K KV の VRAM を 3.00 GiB → 1.59 GiB へ半減。
- **Native HIP Vision エンコーダ（`--mmproj` / `--image`）**：27 層 Qwen3-VL ViT + 2D Vision RoPE + 2×2 Spatial Patch Merger（`450.5 MiB UKA_Q8`）、PPM ネイティブ・PNG/JPEG/WebP（`ffmpeg`）・OpenAI `image_url`（base64 データ URI のみ）対応。
- **OpenAI 互換 HTTP/SSE サーバー（`--serve`）**：Raw POSIX ソケット（既定 `127.0.0.1`、`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`、SSE、`SIGINT`/`SIGTERM` 安全終了）、Tool Calling（`tools` / `tool_calls`）、`reasoning_content` 分離、`B=1..4` 同時バッチ、thinking-off、最終 SSE チャンク `timings` + `usage`（`include_usage=true`）。
- **中国語フィルタ** は `--ban-zh`（ペナルティ −8.0）、`--ban-zh-hard`（禁止）、`--ban-zh-jis2013`（JIS X 0213:2004）に対応します。
- **[サンプリング](docs/COMMON_SAMPLING.md)と会話履歴** は `--temp`、`--top-p`、`--top-k`、`--repeat-penalty`、`--seed` と、完全一致 Radix Prefix Cache（`UKA_PREFIX_CHECKPOINT=1`）に対応します。
- **オフライン Expert 配置評価**：無効時オーバーヘッドゼロの `--expert-trace <csv>` と `tools/expert_oracle.py`。

## 導入方法

ROCm（`/opt/rocm/bin/hipcc`）、CMake、Ninja、OpenSSL Crypto、json-c、LLVM（共有ライブラリ libLLVM を含む）の開発パッケージを備えた環境で次のコマンドを実行してビルドします。

```bash
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc
cmake --build build -j8
```

## 使用方法

### 1. OpenAI 互換チャット + Vision サーバー（DFlash2 + 中国語トークン抑制 + 128K INT8 KV）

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

トークナイザーとモデル設定を読み込むため、`--model` には EXL3 モデルに対応する GGUF を指定してください。

```bash
UKA_DIRECT_LOAD=1 UKA_GDN_DECODE_FUSE=1 UKA_GDN_DECODE_FUSE_IO=1 \
UKA_TREE_EVICT=1 UKA_TREE_EVICT_COMPACT=1 \
./build/uka \
  --model /path/to/models/UD-Q4_K_XL \
  --exl3 /path/to/Qwen3.8-Flash-Next-exl3 \
  --dflash2 /path/to/models/Qwen3.8-Flash-Next-DFlash2 --tree-spec 8 \
  --kv-int8 --max-seq 131072 \
  --prompt "日本の四季について教えてください。" --max-tokens 256
```

Native EXL3 のツリーグラフ再生には、全層で GPU ルーティングが必要です。`UKA_EXL3_TREE_DEVICE_GROUP=0`、トークン単位のルーティング（`UKA_EXL3_MOE_PERTOKEN=1`）、または `--expert-trace` を指定すると、CPU が各層のルーター出力を読めるように、ツリー検証ではカーネルを直接起動します。

### MIX1 Qwen4-35B-A3B

```bash
./build/uka \
  --model /path/to/Qwen4-35B-A3B-mix-xl.mix \
  --ple /path/to/Qwen4-35B-A3B-PLE-Q8_0.gguf \
  --max-seq 4096 --temp 0 --seed 42 --max-tokens 256 \
  --prompt "日本の四季について教えてください。"
```

この例のコンテキスト上限は 4096 トークンで、KV キャッシュは FP16 です。全エキスパートを R9700 に置きます。外部 PLE を使う場合は `--ple` を指定してください。省略すると PLE を無効にします。対応する DFlash2 チェックポイントを使う場合は `--dflash2 /path/to/dflash2 --tree-spec 8` を追加できます。

MIX1 はロード前に `--max-seq` と重み、作業領域、MTP から R9700 の VRAM 使用量を見積もります。予算（既定 31.0 GiB、`UKA_VRAM_BUDGET_GIB` で変更）を超え、8060S が使える場合はまず KV を移し、それでも超える場合は `--twx FILE` の索引と検索も移します。予算は配置の目安です。ローカル KV の上限は 4096（TWX ありで 131072）、オフロード時は 1048576 です。

`--kv-offload-8060s` または `UKA_KV_OFFLOAD_8060S=1` で KV 移動を強制し、`UKA_KV_OFFLOAD_8060S=0` で無効にします。KV 移動時は `UKA_TWX_8060S_EXEC=1`（8060S）または `0`（R9700）で TWX の配置を指定できます。

Native で外部 PLE を使う場合、既定で 1 トークン分のデコードグラフを 1 回の IB 発行で実行します（`UKA_MIX_SINGLE_IB=0` で無効化可）。全体グラフが使える場合に限り適用され、反復ペナルティなどの追加処理はグラフ外で実行されることがあります。`UKA_NATIVE_HCQ=0` を指定すると IB 再生を無効にできます。

MIX1 の Prefill は最大 1024 トークンずつ処理します。固定プレフィックスや会話の分岐点ではチャンクを区切ります。
WMMA が有効でチャンク長が 32 の倍数なら、GDN は 32 トークン単位の WY 表現を使います。MoE はチェックポイントや会話の境界を越えない範囲で、層ごとに最大 4 個の完全なチャンクをまとめて処理します。

#### 35B の Prefill 設定

| 環境変数 | 既定で有効な処理 |
|---|---|
| `UKA_MIX_PF_WMMA` | MIX1 の MAD1・i8 エキスパート、対応する Dense・HC 投影、QSA、チャンク単位の GDN に FP16 WMMA を使用 |
| `UKA_INT8_WMMA_PREFILL` | MIX1 の i8 Dense 投影で活性を量子化し、整数 WMMA を使用 |
| `UKA_GGUF_PF_STAGE2_WMMA` | GGUF の対応する MoE 第 2 段で WMMA と固定順序の加算を使用 |

丸めが変わるため、`--temp 0` でも生成トークンが変わることがあります。従来のスカラー基準（0 ULP）に戻すには、MIX1 では `UKA_MIX_PF_WMMA=0 UKA_INT8_WMMA_PREFILL=0`、GGUF では `UKA_GGUF_PF_STAGE2_WMMA=0` を指定してください。125B EXL3 の `UKA_EXL3_PF_WMMA` は引き続き既定で無効です。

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

GPU 検証スクリプトは再起動後の生成トークン ID を照合し、16K と 64K の文脈でキャッシュ復元時の最初のトークンまでの時間を報告します。`DRY_RUN=1` で実行予定のコマンドを確認できます。

```bash
DRY_RUN=1 scripts/prefix_hierarchy_gpu_verify.sh \
  --bin /path/to/uka --model /path/to/model --out /path/to/new-output-directory
```


## 注意事項・免責

### ベンチマークで使用したドラフターモデルについて
- 本リポジトリにはモデル本体およびドラフターの重みは同梱していません。各外部モデルには、それぞれのライセンスが適用されます。
- 一部の 125B Speculative Decoding ベンチマークでは、[`san-digital/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2) をベースに、EXL3 量子化ターゲットモデルとの整合性および受理率の改善を目的として、日本語・コード・一般文脈を中心に独自の追加蒸留を行った**未公開のカスタムドラフター**を使用しています。
- 内部ベンチマークでは公開ドラフター比で平均約 **5〜6%** のスループット向上を確認していますが、改善幅は入力内容やコンテキスト長などの条件によって変動します。
- 掲載したベンチマークでは、Speculative Decoding を使用しない同一の量子化済みターゲットモデルとの出力の厳密一致を確認しています。公開ドラフターを使用する場合、受理長や生成速度は掲載値と異なる場合があります。

### 「厳密ロスレス（Strict Lossless）」の定義
- 本リポジトリにおける**厳密ロスレス**とは、投機的デコード・Prefix Cache 再利用・各種カーネル／ランタイム最適化を有効にした場合でも、**それらを使わない同一の量子化済みターゲットモデル（greedy / `temp=0`）と生成トークン ID 列が 100% 完全一致すること**を指します（未量子化の FP16/BF16 モデルに対して量子化誤差がゼロという意味ではありません）。

### プロジェクトについて
- 本プロジェクトは、AMD GPU における LLM 推論の高速化および技術検証を目的とした個人の趣味・研究開発プロジェクトです。掲載している性能値は特定環境での実測結果であり、他の環境での性能・動作・互換性を保証するものではありません。

### HTTP サーバーのセキュリティについて
- 内蔵 HTTP サーバー（`--serve`）は**ローカル開発・信頼できる LAN 内での利用専用**です（デフォルトは `127.0.0.1` バインド、認証機能なし）。インターネットへ直接公開しないでください。

### ベンチマークスクリプト内の `gpu-run` について
- `scripts/` や `tools/` の一部スクリプトで使われている `gpu-run` は、開発環境で使用していた GPU 排他ラッパーです。通常の環境では `gpu-run` を外して `./build/uka ...` や `ctest` を直接実行してください。

## ライセンス・帰属・参考文献
- **ライセンス**: [Apache License 2.0](LICENSE)
- **サードパーティ帰属表記**: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
- **参考論文・技術仕様**: [REFERENCES.md](REFERENCES.md)
