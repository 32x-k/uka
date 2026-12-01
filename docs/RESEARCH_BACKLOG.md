# uka 技術調査バックログ・優先順位メモ（重複防止用）

> 最終更新: 2026-11-29

---

## 1. 実装優先順位（未実装・実用候補）

| 優先度 | 技術 | 理由・メモ |
| :---: | :--- | :--- |
| **高** | **GPU Token Histogram** | 970 KiB で `--repeat-penalty` も GPU 内サンプリング完結（実用チャット改善） |
| **高** | **Fused GDN Decode** | 全 36 層（Conv1D + QKV + GDN 再帰融合）で Decode 全体に効果を期待 |
| **高** | **EXL3 爆速化 (HIP Graph + INT8 Dot4 GEMV + Batched MoE)** | 実モデル動作済み (初動 32 tok/s) → HIP Graph 化・`mul1` INT8 Dot4 GEMV (`80949bc`)・Batched MoE (`f6cbf62`) で 100+ tok/s へ |
| **高** | **SpecMoE** | 現行 GGUF でも即検証可能（R9700 Hot 代替 Draft → 正規 Verify、出力分布保存） |
| **中** | **Single-Sequence Checkpoint Cache** | QSA KV + GDN State + Conv1D の RAM 退避（エージェント用途で有効） |
| **中** | **XGrammar** | JSON / Tool Calling の Jump-forward＋構文保証（`--serve` 実用性向上） |
| **中** | **Sparse KV Index Reordering** | QSA Indexer 選択タイルの昇順整列（低コストで検証可能、累積誤差要確認） |
| **中** | **Cache-Aware Grouped GEMM** | 出力タイル処理順序最適化による L2 再利用（Prefill 改善候補） |
| **中** | **HIP Launch Bounds (`amdgpu_waves_per_eu`)** | EXL3 / QSA / MoE カーネル別の VGPR & Occupancy 実測チューニング |
| **低〜中** | **Draft Calibration (`--draft-temp`)** | 確率的 Draft (`--temp > 0`) が前提 |
| **低〜中** | **Vegas (Sparse 選択結果の Draft 再利用)** | 近似による採択率への影響を要検証 |
| **低** | **`hipGraphUpload()`** | 主に初回 Graph 起動レイテンシの改善 |
| **中** | **Last-Layer MoE Pruning** | Prefill 最終層の Attention 後に末尾トークンのみ MoE 実行（完全一致・DFlash2 非使用時） |
| **低〜中** | **HIP Batch Memory Operations** | `hipGraphAddBatchMemOpNode` で GPU 間同期を Graph ノード化（Beta API 要確認） |

---

## 2. EXL3 統合後の研究候補
- **D3D 1.7B 級のオフライン学習**（余剰 8060S で非同期並列 Draft、目標 150〜200 tok/s）
- **SpecForge による専用ドラフター蒸留**（ROCm 公式チュートリアル活用）
- **DraftExpert の層単位残差学習**
- **EXL3 GEMV の命令・帯域最適化**（Split-K / VGPR 削減 / `mul1` INT8 Dot4 / Trellis 直接ロード `5c59a19` / Register Prefetch Ring + `sched_barrier` `2544138` / RMSNorm+Hadamard 融合 `60c1db7` / `global_load_tr_b128` / VOPD Dual Issue / LDS XOR Swizzle、目標 350+ GB/s）
- **EXL3 Mixed-K Unified MoE (`516375f`) ＋ 16/32 行 Trellis 復号共有 (`5398aa6`, `d939b74`) ＋ Verify Row Split (`99b89d8`)**
- **Hot / Cold 配置の再最適化**（EXL3 90.5% 常駐時の共起グラフ調整）
- **HIP VMM (`hipMemAddressReserve` / `hipMemMap`)** による KV 動的拡張
- **MonoMoE（単一 MoE 層の 1 カーネル融合）** / **GEAK v4 (`perf_knowledge`)** 自動探索

---

## 3. 実装済み（既出・重複調査不要）
- `hipHostRegister` 直列化＋`madvise(MADV_WILLNEED)`（ロード 12 秒）
- GPU 間直接同期 (`hipStreamWriteValue32` / `WaitValue32`) ＋ `HSA_USERPTR_FOR_PAGED_MEM=0`
- 8060S → R9700 Cold 出力 per-32 INT8+scale 圧縮
- 4-Q-head GQA KV 共有 WMMA FlashAttention-2 ＋ `< exp(-10)` 動的 V-tile skip
- QSA Sparse Indexer ＋ Tile-Sparse WMMA (Prefill) ＋ Sparse Split-K (Decode) ＋ **HIP Graph Node Update (`pre_sparse_graphs_`)**
- ASAP 型デュアル・マイクロバッチ A/B パイプライン
- Chunkwise WY (BT=32) GDN ＋ Register-Resident 4-col GDN Verify Scan
- `Q5_K` MoE Stage1 WMMA ＋ `m<=32` Cold Tail パッキング ＋ `gfx1151` Few-Row `Q4_K` MoE WMMA
- Training-Free Cold Expert Pruning ＋ ASET (`UKA_COLD_PRUNE`, 既定 OFF)
- 共起・Cold-Wait 最適化 Hot Expert 配置ツール (`scripts/optimize_hot_profile.py`)
- Arctic 方式 C++ `SuffixDrafter` (`--suffix-draft`) ＋ `BanditSpecController` (`bandit_spec.hpp` → `speculative_step()` 接続済み、`UKA_BANDIT_SPEC=0` で旧ヒューリスティックに復帰)
- 248K 語彙 GPU Sorting-Free Top-K / Top-P サンプリング (`launch_gpu_sample_top_kp`)
- EXL3 RDNA4 (`gfx1201`) + RDNA3.5 (`gfx1151`) カーネル基盤（1.5〜4.0 bpw、厳密 FP16 `mul1`、1KB FP8 LUT + FP8 WMMA、2 カーネル融合 MoE、Temporal Hint）

---

## 4. 見送り・No-Go（重複調査不要）
- **Tree Verify (EXL3) の HIP Graph 化**: 2026-12-01 監査 (`bench_out/prof2_t8{,f}`, `prof2_plain`)。tree8 verify は 1 step ≈ 2300 launches、stream1 busy 81%。ギャップの内訳: 36 個の >100µs ギャップ計 39ms (marginal DtoH + DFork 構築 + spec 書き込み等の逐次ホスト区間) と ~35k 個の平均 4µs ギャップ計 146ms。後者は **plain decode (Graph 使用済み) でも同じ ~3.9µs/カーネル** の GPU 側ターンアラウンド気泡であり、Graph 化してもほぼ回収できない。加えて verify ループ内に host-data 依存が残る (`vs_rids_` ルータ結果の pinned 読み取り → per-layer expert bucketing、8060S cold-expert 経路の `hipStreamSynchronize(hs)`、`spec.base_pos` スカラ引数、GDN parity pool の step 依存ポインタ) — 実質「MoE dispatch の device 化」を要する大改修で ROI なし。残り改善は kernel 数そのものを減らす多段融合のみ (bit-identity 制約で難度高)。GDN 融合 (b862073) で -4300 launches/48tok ≈ +0.8% 実測済みがこの路線の上限規模感。
- **DFly2 チェックポイントを Tree Verify のドラフターとして使う**: `/path/to/work/dfly2/runs/smoke_hardening` の gen_* は全て 8 step の smoke 産物（top1≈0, val_accepted_length_proxy≈1.0）。命名も trainer 流 (`layers.0.attn.*`, `embed.weight`) で `Dfly2Loader` 期待の DFlash2 流 (`layers.{i}.self_attn.*`, `token_embd.weight`) と不一致。さらにエンジン側は `load_dfly2()` がホスト常駐検証のみで、推論配線 (dfly2_qsa_ops.hip) が未実装 — 接続はドラフトモデル全体の GPU forward を新規実装する規模。2026-12-01 時点で usable なチェックポイントなし → skip。
- **AsyncEP / ZeRO-Prefill 型 Cold 重み転送**: OCuLink 7.23 GB/s の壁
- **`hipMallocManaged`**: 4.3 s/GiB ＋ XNACK 非対応
- **既存 `Q4_K` のロスレス圧縮 (MINE/zlib)**: 3.8% しか縮まず
- **`UKA_Q8` Wide-K INT8 WMMA (`6ab3b1b`, reverted)**: 実機 ASAP パイプラインで -10% リグレッション
- **W4A4 INT4 WMMA**: Perplexity 劣化（3.77 → 5.45）
- **超低ビット KV Cache (KIVI / TurboQuant)**: 256K INT8 でも 3 GiB、R9700 では展開コストで逆効果
- **HSA / AQL 直接パケット同期**: `WriteValue32/WaitValue32` で 9 割回収済み、実装負担過大
- **DoSA**: 128K では Indexer が既に 1〜2 秒のため効果 < 1%
- **AMD Monokernel (`sgl-amd-mono`) / Continuous Batching + Unified Radix Cache / TreeWY / Lookahead Decoding / CacheBlend**: 移植・設計負担が過大または GDN 再帰依存と非整合
- **Universal Assisted Generation**: Flash-Next には公式 DFlash2 があるため不要
- **D3D 8B 級学習 (360 GPU 時間) / MagnumQuant / PuzzleMoE / R4NX / CurveTQ**: 学習コスト過大または再量子化・専用ウェイト変換必須
- **EVICT 直接移植**: 既存 `Adaptive Verify Budget` + `BanditSpec` と重複のため不要
- **XDNA2 NPU 系**: 参考資料のみ（現時点で導入予定なし）
