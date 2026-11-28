# uka 採用技術・最適化サマリー（2026-11-29）

## 1. ハードウェア・モデル環境
- **Primary GPU**: AMD Radeon AI PRO R9700 (`gfx1201`, RDNA4, 31.86 GiB VRAM, OCuLink 実測 **7.23 GB/s**, XNACK 非対応)
- **Helper GPU**: AMD Radeon 8060S (`gfx1151`, RDNA3.5, 96 GiB UMA 実測 **222 GB/s**, XNACK 非対応)
- **対象モデル**: `Qwen3.8-Flash-Next` (`qwen4exp`, 125B MoE, 48 層 = 36 GDN + 12 QSA, 512 experts top-10, 104 GiB `UD-Q4_K_XL` GGUF)

---

## 2. 実測ベンチマーク推移（`--kv-int8`, `UKA_PIN_CHUNKS=4`, `HSA_USERPTR_FOR_PAGED_MEM=0`）

| 指標 | 最適化前 | 最新 (`b418dec`) | 改善 |
| :--- | :---: | :---: | :---: |
| **モデルロード (warm cache)** | 15〜30 分 | **12.1 s** | **約 75〜150x** |
| **16K Prefill** | 1,650 tok/s | **1,806〜1,850 tok/s** | **+9.5〜12.1%** |
| **128K Prefill (131,072 tok)** | 674 tok/s (194.5 s) | **1,552.7 tok/s (84.42 s)** | **2.30x (-110.1 s)** |
| **128K 後 Decode** | 32.9 tok/s | **41.82 tok/s** | **+27.1% (+8.9 tok/s)** |
| **短文 Decode (無劣化)** | 45.0 tok/s | **45.7 tok/s** | +1.6% |
| **短文 Decode (`UKA_COLD_PRUNE=0.5`)** | 45.0 tok/s | **51.84 tok/s** | **+15.3% (+6.9 tok/s)** |
| **短文 Decode (DFlash2)** | 56.7 tok/s | **57.8+ tok/s** | GPU 間直接同期 |

---

## 3. 採用・実装済み技術一覧

### A. メモリ・ロード・GPU 間同期
| 技術 | 実装内容・効果 | 精度影響 |
| :--- | :--- | :---: |
| **`hipHostRegister` 直列化＋`madvise(MADV_WILLNEED)`** | VRAM アップロード完了後に 4 チャンク並列で 8060S UMA 登録＋PLE テーブル先読み。ロード **15〜30 分 → 12 秒** | 無劣化 |
| **GPU 間直接同期 (`hipStreamWriteValue32` / `WaitValue32`)** | Decode / Verify の CPU スピン待機を撤廃し、GPU コマンドプロセッサ間で直接同期（`c00f7ed`） | 無劣化 |
| **`HSA_USERPTR_FOR_PAGED_MEM=0`** | R9700 ↔ 8060S 共有交換バッファ (`SharedBuffer`) をドライバー管理 GTT 経路化（Decode +2 tok/s） | 無劣化 |
| **8060S → R9700 Cold 出力 per-32 INT8+scale 圧縮** | OCuLink 経由の Cold MoE 出力転送量を半減（16K -246 ms, `12ea0ae`） | ほぼ無劣化 |

### B. QSA (Qwen Sparse Attention) 高速化
| 技術 | 実装内容・効果 | 精度影響 |
| :--- | :--- | :---: |
| **4-Q-head GQA KV 共有 WMMA FlashAttention-2** | 4 Q-heads × 16 Q-tokens を 1 ブロックで処理し KV ロードを 1/4 化（INT8/FP16 両対応、36K -6.8 s, `e56fc21` / `12ea0ae`） | 無劣化 |
| **`< exp(-10)` 動的 V-tile skip** | 寄与が `exp(-10)` 未満の 32-token KV ブロックで V ロード・dequant・PV 演算を省略（128K -5.35 s, `4e2362c`） | ほぼ無劣化 |
| **QSA Sparse Indexer ＋ Tile-Sparse WMMA (Prefill)** | GGUF 内蔵の学習済み Indexer 12 層 (39.3 MiB, BF16)＋BF16 WMMA＋RDNA4 WMMA 64×32 スコアリング＋並列 Top-K（Sink 8 + Top-64 + Local 32 タイル）。**128K Prefill 674 → 1,375 tok/s**（`1ffb063`） | モデル本来仕様 |
| **QSA Sparse Indexer ＋ Sparse Split-K (Decode)** | 単一トークン Decode でも 2048 tok 超で Sparse Split-K を発動（128K 単層 QSA `935 → 281 µs` = **3.32x**、**128K Decode 34.8 → 41.8 tok/s**, `c258835`） | モデル本来仕様 |

### C. MoE / GDN 演算・パイプライン高速化
| 技術 | 実装内容・効果 | 精度影響 |
| :--- | :--- | :---: |
| **`Q5_K` MoE Stage1 WMMA 化＋`m<=32` Cold Tail パッキング** | フォールバック解消＆極小バッチ 2 Expert を 1 CTA (64行) にパッキング | 無劣化 |
| **ASAP 型デュアル・マイクロバッチ A/B パイプライン** | 1 チャンクを A/B に 2 分割し、8060S Cold MoE を R9700 の次マイクロバッチ Attention/GDN/Router の裏に完全隠蔽（追加メモリ 0 B、**128K 1,375 → 1,553 tok/s**, `f113763`） | 無劣化 |
| **Register-Resident 4-col GDN Verify Scan** | 小 `T` (`T=2..16`) Verify 時の GDN スキャンを 1 wave 4 列担当で Q/K ロード共有（`T=6`: **1.80x**, `T=8`: **1.67x**, `f471ce7`） | ビット完全一致 |
| **`gfx1151` Few-Row `Q4_K` MoE WMMA** | 8060S 上の極小バッチ (`m=3..16`) 専用 `fewrow_q4k_dot` / `fewrow_q4k_wmma`（`m=8` packed **1.26x**, `f471ce7`） | 誤差 `0` |
| **Training-Free Cold Expert Pruning ＋ ASET (`UKA_COLD_PRUNE`)** | ルーター Top-10 正規化と全 Hot Expert を維持しつつ、低重み Cold Expert (`w < top1_w * ratio`) をスキップ。`0.5` で **Decode 45.0 → 51.8 tok/s**（`3c00099`） | 近似（既定 OFF） |

### D. Speculative Decoding・EXL3 次世代基盤
| 技術 | 実装内容・効果 | 精度影響 |
| :--- | :--- | :---: |
| **Arctic 方式 C++ `SuffixDrafter`** | GPU 計算ゼロの CPU Suffix Tree ドラフター（128K 履歴で **`1.45 µs/call`**, `b418dec`） | 無劣化 |
| **EXL3 RDNA4 (`gfx1201`) + RDNA3.5 (`gfx1151`) バックエンド基盤** | safetensors ローダー、Wave32 内 128 点 Hadamard 融合 Trellis GEMV（**141 GB/s**）、M=16/64 WMMA（**10x**）、2 カーネル融合 MoE（**105 µs/層** on R9700 / **130 µs/層** on 8060S）、半ビットレート（1.5/2.5/3.5 bpw）＋厳密 FP16 `mul1` 式（`f0fc9ae`, `9b8f31c`, `56d28b7` + 半ビット実装済） | CPU 参照一致 (`cos > 0.99999997`) |

---

## 4. 検証済み No-Go（再検証不要）
- **AsyncEP / ZeRO-Prefill 型 Cold 重みストリーミング**: OCuLink 7.23 GB/s の壁で 1 層転送に ~144 ms かかり演算（15.5 ms）の裏に隠れないため不可
- **`hipMallocManaged`**: 実測 4.3 s/GiB（`hipHostRegister` の 11 倍遅い）＋ XNACK 非対応で不可
- **既存 `Q4_K` へのロスレス圧縮（MINE/zlib）**: 実測 3.8% しか縮まず不可
- **`ProCreations/Qwen3.8-Flash-Next-DSpine-preview`**: step 9,145 打ち切り版（DFlash2 より遅い）で見送り
- **`IQ3_XXS` GGUF**: 8 種混合量子化（型 ID 42 含む）のため見送り

---

## 5. 今後のロードマップ
1. **EXL3 (`2.18bpw_h6_ng8`) 実モデル統合**: R9700 に ~90.5% Hot Expert 常駐（頻度プロファイル併用で実効ヒット率 97〜99%）→ **Decode 100+ tok/s**（DFlash2 併用でさらに上積み）
2. **RDNA4 Native FP8 WMMA (`v_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`)**: 理論 2 倍 TFLOPS を活かした Prefill GEMM / FlashAttention / EXL3 WMMA のさらなる高速化
3. **`SuffixDrafter` × DFlash2 ハイブリッド投機**: コード生成・反復処理での無料ドラフト統合
4. **長文 NIAH (32K〜128K) 精度検証**: QSA Sparse Indexer の長文リコール裏取り
