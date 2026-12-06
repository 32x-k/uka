# uka 技術サマリー

> 対象リビジョン: `main@43d0c85`（2026-12-06 時点の publish-prep 基準）。
> ここに書く数値は、実測レポートまたは実装コミットで確認したものだけを使う。tok/s は特に断らない限り decode、精度比較は greedy の厳密 token-ID parity を意味する。

## 1. 現在の実行基盤

uka は、RDNA4 `gfx1201` R9700 32 GiB と RDNA3.5 `gfx1151` 8060S UMA GPU を組み合わせた AMD 向け推論ランタイムである。主要構成は次の 3 系統。

- **GGUF / Qwen4-35B-A3B `UD-Q4_K_M`**: DFlash2 tree speculative decoding。日本語出力は外部パッチ済み GGUF head に差し替えられる。
- **EXL3 / Qwen3.8-125B-A3B**: low-rate EXL3 と 4.05 bpw Vemloir。R9700 に hot expert、8060S UMA に cold expert を置く。
- **HTTP Server / Multi-Session Batching**: OpenAI-compatible API、Tool Calling、翻訳 sidecar、単一/複数セッションの実行を提供する。

GPU 実行は従来の HIP/ROCm 経路に加えて、native AMD runtime 基盤が `P0`〜`P5` まで入った。native runtime は推論既定ではなく、監査・転送・parity harness と限定経路の基盤として扱う。

## 2. マージ済みの主要マイルストーン

### 2.1 Multi-Session Batching と HTTP Server

- `23a2861` で EXL3 batched session decode、`331513c` で OpenAI-compatible HTTP server の multi-session 実行が入った。
- batch 実行は `B=1..4` を対象にし、server 経路でも複数セッションを扱える。
- 現行の batch decode は制約付きの fast path であり、EXL3・INT8 KV・GPU router・penalty なし greedy という条件を満たす経路で使われる。汎用の arbitrary continuous batching ではない。

### 2.2 Qwen4-35B-A3B `UD-Q4_K_M`

- `fcabda0` で Qwen4-35B-A3B 対応、`efe27d4` で tokenizer fast-path、`585f80b` で TreeWY verify、`55ba87d` で外部パッチ済み GGUF output head（`JA-NoZhLeak`）が入った。
- `JA-NoZhLeak` head は vocab 155,464（153,699 + 1,765）で、`special_vocab151646_zhhead153669` の中国語 token を除去する。EN/JP/CODE 向けに `Q8_0+IQ4_XS`、`Q5_K+IQ4_XS`、`Q5_K+Q5_K` の 3 種が使える。
- `8dd4699` の `P3` は Q5_K/IQ4_XS gate/up の展開重みを routed rows 間で再利用する。EN adaptive benchmark で **122.92 tok/s**、EN は **+3.14 tok/s**、JP は **+1.07 tok/s**、verify kernel/launch 数は **13→8**、回帰最大は JP3 で **-0.71%**、exact output parity を確認した。
- `43d0c85` の `P3-C` は GDN commit state を受理ループ内で register-resident に保つ。35B median で **+5.22%**、125B median で **+1.25%**、35B `en2` は **120.87 tok/s**。35B/125B とも全測定 prompt で **256/256 token parity** を確認した。
- HIP Graph 化した 35B verify は既定で有効だが、verify 経路の非決定的な稀な flip が観測されているため、tree verify は引き続き厳密 parity 前提の監査対象である。

### 2.3 125B EXL3 / Vemloir 4.05 bpw H8

- `c399810` で Vemloir 4.05 bpw H8 head-dim-64 MoE 対応が入った。32 GiB R9700 で 256K context を対象にする。
- uniform hot=180、frozen placement、FP16 KV の校正条件で、R9700 headroom **3.022 GiB**、4K prefill **802.06 tok/s**、16K prefill **761.43 tok/s**、9/9 short-generation cases で **256/256 frozen-ID parity** を確認した。
- `16dce08` の native `NG8` PLE streaming と `70266bf` の measured 4.05 bpw EVICT LUT により、長文脈の tree decode が実測ベースで調整される。
- 256K までの長文脈 tree decode は平均 **59.1 tok/s**、code prompt で **68.7 tok/s** を記録した。32K/64K/128K/256K の固定幅測定では 49.82/50.47/46.71/39.75 tok/s から EVICT 適応幅で 55.26/53.33/57.89/59.47 tok/s（**+10.9/+5.7/+24.0/+49.6%**）になった。
- ただし、この長文脈 benchmark は `--kv-int8` で実行され、4.05 bpw LUT は FP16 KV で校正されている。runtime はこの組み合わせを `UNCALIBRATED` と表示し、適応幅はヒューリスティック扱いである。

### 2.4 Native AMD Runtime `P0`〜`P5`

- `df69176`（P0）で runtime 分離、`84fb703`（P1）で KFD/PM4 queue、`9c75fd4`（P1b）で native PM4 kernel dispatch と isolated HIP parity harness、`4105126`/`63b4d7d`（P1c）で queue lifetime と wrap accounting stress が入った。
- `23fb4e2`・`846793c`・`28a8f1d`（P2）の native HCQ replay / dependency serialization / PM4 execution barrier は gfx1151 E2E p50 を **8.335 µs**（HIP prebuilt **19.171 µs**、**2.30x**）にした。これは単一 batch GEMM microbenchmark の値であり、推論全体の速度倍率ではない。
- `3d8f42c`（P3）の native SDMA timeline / cross-GPU staged copy path は gfx1151→gfx1201 p50 を **30.101 µs**（HIP memcpy **57.348 µs**、**1.91x**）にした。`1f19b88`（P4 merge、`b6d04b5`/`7131b80`/`430faf8`）では 5 real kernel を両 arch に移植し、gfx1201/gfx1151 それぞれ **5/5 PASS**、output mismatch 0 を確認した。
- `698b287`（P5）で native runtime host artifact の linkage audit が CTest 化され、HIP/ROCr 動的依存 **0** を確認した。

### 2.5 Test / integration

- `0ead11b` で CTest label が整備された。CPU-only lane は `cpu-fast` と `cpu-integration`、GPU lane は `gpu-smoke` と `gpu-full`、native runtime の CPU audit は `native-isolated` に分かれる。
- `f69904b` で OpenAI Tool Calling、thinking 制御、streaming/non-streaming `reasoning_content`、`<tools>` XML fallback が入った。`68b2269` で server の既定 bind は `127.0.0.1` である。

## 3. Negative Results / Rejected（再実験禁止または条件付き保留）

これらは「未検証」ではなく、実測して採用条件を満たさなかったものである。同じ仮説を再試す場合は、少なくとも記載済みの失敗理由を設計上回避していることを先に示す。

| 項目 | 判定と理由 |
| --- | --- |
| `P0_MID_VERIFY_TREE_COMPACTION` | **NO-GO。** 100 tok/s には round あたり 20.47 ms の追加削減が必要だが、oracle compaction でも **1.005 ms/round** しか得られず、実用上の strict rule の net gain は **0.003309 ms/round**。gap は per-layer MoE serialization であり、tree 形状圧縮では埋まらない。 |
| DSpine ACI-Lite | **NO-GO。** `98d02c8`/`d260437` で transfer space、CPU parity、balanced pilot、fixed Tree8/EVICT replay まで作られたが、厳密出力を保ったまま採用できる end-to-end 改善を再現できず、main merge・既定化に至らなかった。 |
| `P1_CARRYOVER_DRAFTING` | **NO-GO。** rejected-tap carryover は decode **-13.21%**、E2E **-12.60%** の回帰。en2 carryover commit tok/step は 2.68→2.63、採択率は 0.392→0.256 に悪化し、draft-token と先端位置の質を同時に満たせなかった。 |
| `--hot-profile` on Vemloir | **NO-GO。** learned profile は全 budget で uniform より遅く、uniform180 は 4K/16K prefill **800.95/760.00 tok/s**、plain **35.34 tok/s**、P0 prefix **9/9** に対し、profile180 は **789.03/747.69 tok/s**、plain **34.82 tok/s**、P0 prefix **3/9**。hot/cold 分割が reduction order 上 bit-neutral でないため、lossless replacement にならない。 |
| Native `blk.40` MTP | **NO-GO。** Qwen4-35B embedded NextN drafter は実装済みだが、`--spec-draft 1..4` の全 depth・全 prompt で plain より低速。accepted length は depth を増やしても約 **2.1〜2.45 tok/step** に飽和し、s1 の 74.3/78.4/70.4/73.9 tok/s は plain の 94.7/94.4/94.5/92.5 tok/s を下回った。DFlash2 tree と競合しない。 |
| `gcn-iterative-minreg` on Q8 GEMV | **NO-GO。** VGPR は 35→20 に減るが、minreg が 4 本の入力ロード先レジスタを再利用して各ロードを `vmcnt(0)` で直列待ちする。HIP graph replay は **2.563→3.409 µs（+33.0%）**、direct は **9.270→13.205 µs（+42.4%）**。 |
| EXL3 `gmoe_prep` 1×16 expansion | **NO-GO。** 2×8 row batch を 1×16 row に広げると出力は bit-exact でも、R9700 HIP graph が **180.764→192.932 µs（+6.73%）**、8060S が **346.494→376.034 µs（+8.53%）**。デコード回数を減らすだけでは利益にならない。 |
| GDN Verify parent-state cache | **NO-GO。** 20/20 条件で bit-exact、8060S EXL3 B=16 の VM/VS wait は半減したが、graph median は **+0.1%**、GGUF B=2/4 は **+8.6/+6.4%** の回帰。読み出し削減が依存律速の改善に結び付かない。 |
| TreeWY strict replacement | **NO-GO。** TreeWY は演算順が元 recurrence と異なり、conv 履歴は 8/8 一致でも Verify output と確定 state は **0/8 一致**。厳密一致を要求する GGUF 既定経路を置き換えられない。 |
| PHOTON-DFlash2 online retrieval | **experimental_hold / main 未merge・experimental branch では default OFF。** 256K host-pinned KV offload で online は stock 19.98→21.43 tok/s（**+7.26%**）、oracle は +3.45%、VRAM residual overhead は **0.103 GiB**、pinned host K/V は 262,144 rows で **10,240 MiB**。別の長文脈 spot では +9.5% が観測されたが、unseen 33K coding-agent holdout の hierarchical virtual は mean decode gain **+2.79%** にとどまり、5%超えの採用条件を満たさなかった。virtual packing で位置意味を変えるため、既定 ON にしない。 |

## 4. 使い方の要点

- 既定の安全側 API/server 実行は HIP runtime と既存の推論経路を使う。native runtime は audit/parity harness として扱う。
- モデル・head・hot profile はローカル絶対パスに依存しない。`UKA_MODEL_DIR`、`UKA_QWEN_CKPT`、`UKA_DFLASH2_QWEN4_DIR`、`UKA_HOT_PROFILE` などの env または CLI 引数で指定する。
- 公開環境では `cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc` のあと、`ctest -L cpu-fast` と `ctest -L cpu-integration` を少なくとも通す。GPU 実測は別途 lease 付き環境が必要である。
