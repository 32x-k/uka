# DFly2 ローカル蒸留 P0 設計: Qwen3.8-Flash-Next (QSA12) → DFly2 Student

> 作成: 2026-11-30 / ブランチ `dfly2-distill-p0`
> 参照実装: Tencent AngelSpec (`github.com/Tencent/AngelSpec`, DFly2 = `angelspec/models/draft/dspark.py` 系, 技術レポート arXiv:2611.34776)

---

## 1. uka 現行アーキテクチャ監査（正確な数値・shape）

### 1.1 ターゲットモデル Qwen3.8-Flash-Next (`qwen4exp`)

`Qwen4ExpConfig`（`include/uka/gguf.hpp:41-89`）および `src/engine.cpp` の実値:

| 項目 | 値 | 根拠 |
| :--- | :--- | :--- |
| 総レイヤー数 | **48**（36 GDN + **12 QSA**） | `block_count = 48`, `full_attention_interval = 4` |
| QSA レイヤー ID（0-indexed） | **{3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47}** | `lw.is_qsa = ((l + 1) % 4 == 0)` (`src/engine.cpp:1100`) |
| hidden_size `H` | **2560** | `embedding_length = 2560` |
| Hyper-Connections | 4 streams, low-rank 320 | `hc_count = 4`, `hc_low_rank = 320`; `d_R_ [4, 2560]` |
| MoE | 512 experts, top-10, expert FFN 640, shared FFN 640 | `expert_count=512`, `expert_used_count=10` |
| GDN (SSM) | conv kernel 4, state 128, k-heads 16, v-heads 48, inner 6144 | `ssm_*`; state `[48, 128, 128]`, conv `[10240, 3]` |
| context_length | 262,144 | `context_length` |
| vocab_size | 248,320 | `d_logits_ [vocab]`, mask token 248077 |
| RMSNorm eps | 1e-6 | `rms_eps` |

### 1.2 QSA (Qwen Sparse Attention) 層の正確な仕様

`src/engine.cpp:1630-1686` / `src/kernels/qwen4_ops.hip:796-888` / `src/kernels/prefill_ops.hip:1113-1177` より:

| 項目 | 値 | 備考 |
| :--- | :--- | :--- |
| `n_q` (Q heads) | **24** | `head_count = 24` |
| `n_kv` (KV heads) | **2** | `head_count_kv = 2`（GQA 比 **12:1**） |
| `head_dim` | **256** | `key_length = value_length = 256` |
| Q 射影出力 | `n_q × 2 × hd = 12,288` | **ゲート付き attention**: `q_full[T, 24, 512]` の前半 256 が Q、後半 256 がゲート `g`、出力 `attn_out ⊙ sigmoid(g)`（`qsa_*_attn_gated` カーネル） |
| K/V 射影出力 | `n_kv × hd = 512` ずつ | `d_k_raw_ / d_v_raw_ [512]` |
| attention scale | `1/√256 = 1/16` | `1.0f / std::sqrt(float(hd))` |
| QK-Norm | RMSNorm（`attn_q_norm`, `attn_k_norm`, 各 `[256]`）→ RoPE の前に適用 | `rms_norm_and_neox_rope_row` |
| RoPE | **NeoX partial**: 先頭 `n_rot = 64` 次元のみ回転（ペア `(i, i+32)`, i∈[0,32)）、残り 192 次元は無回転（`rope_dim = 64`）。θ = **10,000,000**（`rope_freq_base = 1e7`） | `qwen4_ops.hip:824-836` |
| KV cache FP16 | `k_cache_[l]`, `v_cache_[l]`: **`[n_kv=2, max_seq, hd=256]`** per QSA 層 | `engine.hpp:255-256` |
| KV cache INT8 (`--kv-int8`) | `k_q8 [2, max_seq, 256]` + `k_scale [2, max_seq, 8]`（**per-32 block** absmax INT8、V 同様）。VRAM -47% | `engine.hpp:257-260`, `qwen4_ops.hip:2926+` |

### 1.3 Sparse Indexer（QSA 内蔵、学習済み）

`include/uka/prefill_kernels.hpp:255-286` / `src/kernels/qwen4_ops.hip:2995-3092` / `src/kernels/prefill_ops.hip:4977-5116` より:

| 項目 | 値 |
| :--- | :--- |
| Indexer Q heads | **4** × 128 dim（`indexer_head_count=4`, `indexer_key_length=128`） |
| Indexer K | 単一ヘッド 128 dim、RMSNorm + NeoX partial RoPE（n_rot=64, θ=1e7）後に **4 トークン平均プーリング** → `idx_k_cache_[l] [max_seq/4, 128]` FP16（`decode_pool_key` / `qsa_idx_k_norm_rope_pool_batch`） |
| Indexer 重み | `idx_q_proj`（GGUF: →512 / EXL3: q+k 融合で →640 = 512+128）, `idx_k_proj`（→128）, `idx_q_norm`, `idx_k_norm` 各 [128] |
| タイル | **1 タイル = 32 トークン = 8 pooled keys** |
| タイルスコア | `score(tile) = max_{b∈8 keys} Σ_{h=0..3} max(0, q_h · k_b)`（ReLU 後 head 和 → tile 内 max） | `decode_tile_scores` |
| 選択 | **Sink 8 タイル + Top-K 中間タイル + Local 32 タイル**。`top_k_tiles = indexer_top_k/32 = 2048/32 = 64`。上限 `kMaxSparseTiles = 128` → 最大 8+64+32 = **104 タイル ≈ 3,328 トークン** |
| 発動条件 | Prefill: `kv_chunk > indexer_top_k(2048)`。Decode: `--kv-int8` かつ `cur_pos+1 > 2048`（`decode_index_enabled_`, `src/engine.cpp:1421`, `2867`） |
| Indexer top-K 予算 | `indexer_top_k = 2048` トークン（64 タイル分） |

### 1.4 現行 DFlash2 (`src/dflash2.cpp`, `include/uka/dflash2.hpp`)

| 項目 | 値 |
| :--- | :--- |
| 層数 / hidden / inter | **5 層**, H=**2560**, inter=**7680**（dense SwiGLU） |
| heads | **32 Q / 8 KV**, hd=**128**（GQA 4:1）, 窓 2048 |
| 入力特徴 | **5 層 tap**: ターゲット層 **{5, 15, 25, 35, 45}** の層出力後 R（4 HC streams の平均, `dflash2_stream_mean`）→ `captured [rows, 5×2560]` → `fc [2560, 12800]` + `hidden_norm` RMSNorm → 2560 |
| Context KV | `commit_context`: commit 済み全トークンの tap 融合 hidden から層ごとに k/v_proj → **K: RMSNorm + NeoX RoPE θ=10,000 (全 128 次元)** → FP16 ring `[8, 2048, 128]` × 5 層 |
| ドラフトブロック | `draft_block(k, base_pos, anchor_id)`: B = 8 (k≤7) or 16 行。row0 = `E(anchor)`, row 1..B-1 = `E(mask_id=248077)`。位置 = `base_pos + row` |
| Attention | ring KV(≤2048) + ブロック KV(B) に対する**非因果** SWA（全行が全ブロック行を参照。ブロック入力は anchor+mask のみで将来 GT 情報を持たない） |
| 層構造 | pre/post 両方に **2-tap 動的 depthwise conv**（`conv_proj →640 → group16 の 2-tap`, base `[2,2,2560]`）、QK-RMSNorm + RoPE、残差 + RMSNorm 融合 |
| 候補選択 | 共有 LM head → logits、selector `w_sel_proj [256, 2560]` + Rank-256 双線形 codebook (`pred_cb/succ_cb [vocab,256]`) で Top-16/位置 + edges[16,16]、CPU 貪欲パス選択 |
| RoPE | NeoX **full**（全 128 次元ペア `(i,i+64)`）, θ=**10,000** |

---

## 2. AngelSpec DFly2 との厳密マッピング

### 2.1 DFly2 公式仕様との対応（AngelSpec `dfly2_hy_v4_flash_draft_config.json` 基準）

| DFly2 概念 | Hy4-flash 公式値 | uka/Qwen3.8 への対応 |
| :--- | :--- | :--- |
| `target_index_layer[i]` | [25,29,33,37,41]（draft 層 i が参照する target indexer 層） | **draft 層 i ↔ QSA 層 {15, 31, 47}**（12 QSA 層を均一 3 分割 + 最深層を含む、Hy4-flash が最深層 41 を含むのと同じ方針） |
| `target_index_topk` | 2048 | **2048**（uka の `indexer_top_k` と一致。sink8+local32 タイルを含めると実効 ~3,328 トークン） |
| `target_kv_layers[i]` | [25,29,33,37,41] | 同上 **{15, 31, 47}** — draft 層 i はペア QSA 層の `k_cache_/v_cache_` を直接参照（KV Share: Student 側 context K/V 射影ゼロ） |
| `target_attn_init_layers[i]` | [25,29,33,37,41] | 同上 — Student attention をペア QSA 層の重みで初期化 |
| `mtp_fusion` | `"slot0"` | **slot0**: `f = eh_proj(enorm(E(x_a)) ∥ hnorm(h_final))` を anchor スロット入力に加算。`h_final` = 最終承認トークンの target 最終層 hidden |
| `enable_hidden_correction` | true | `h' = h + SwiGLU(norm(h) ∥ norm(e_prev))`（down_proj ゼロ初期化） |
| `enable_confidence_head` | true | 採択率予測ヘッド（P1 以降） |
| `attention_type` | `"mla"`（Hy4 は gated MLA） | uka では **`"gqa_gated"`**: 24Q/2KV hd256 + sigmoid ゲート（QSA 互換） |
| block 構成 | block_size 16（anchor + 15 mask） | **anchor + 5 候補（B=6）**（P0 指定。B は 16 まで拡張可能） |
| 埋め込み / lm_head | target 共有・凍結 | `token_embd` / `output` を target と共有（凍結）。248,320 語彙 |
| mask_token_id | 120009 (Hy4) | **248077**（uka 現行 DFlash2 と同値） |

**Student 規模（~500M クラス, 3 層, H=2560）**:

| 部品 | shape | パラメータ |
| :--- | :--- | ---: |
| 3× Attention | q_proj [12288,2560] + k/v_proj [512,2560]×2 + o_proj [2560,6144] | 3 × 49.8M = **149.4M** |
| 3× MLP (SwiGLU, inter 7680) | gate/up [7680,2560], down [2560,7680] | 3 × 59.0M = **176.9M** |
| tap 融合 fc（任意, DFlash2 互換） | [2560, 12800] + norm | **32.8M** |
| MTP fusion | eh_proj [2560, 5120] + norms | **13.1M** |
| Hidden correction | gate/up [I,5120], down [2560,I] (I=2560) | **19.7M** |
| 候補 selector / confidence | [256,2560] + codebook（推論用） | ~0.7M |
| **合計（学習対象）** | | **≈ 393M** |

Embedding + lm_head は target 共有・凍結のため Student 固有パラメータに含めない（共有でも物理メモリ増なし）。inter=7680 は「shared expert 640 + 頻出 routed expert 11 個分」(12×640) に相当し、初期化戦略 A/B の両立が可能。

### 2.2 3 層ペアリングの根拠

- QSA 層集合 {3,7,11,15,19,23,27,31,35,39,43,47} から **{15, 31, 47}** を選定:
  - 均一サンプリング（QSA index 3, 7, 11 → 深度 31%, 65%, 98%）+ 最深層 47 を含む（Hy4-flash が 41=最終層をペアに含むのと同じ）
  - 層 47 の KV は最新コンテキストを最も反映。層 15 は DFlash2 の tap {15,35} と重なり既存キャプチャ経路と整合
- 代替案（要 ablation）: {11,27,43}（最深層を fusion に任せる）, {7,23,39}（浅め均等）

### 2.3 初期化戦略 A/B/C 互換テンソル対応表

| Student テンソル | shape | A: Target QSA コピー | B: DFlash2 転用 | C: ランダム |
| :--- | :--- | :--- | :--- | :--- |
| `layers.{i}.self_attn.q_proj.weight` | [12288, 2560] | `blk.{15,31,47}.attn_q.weight` 直コピー | DFlash2 `q_proj [4096,2560]` → **shape 不整合**（24×512 vs 32×128）。先頭 24 head 相当を dim 再構成して流用は可だが非推奨 | Xavier |
| `layers.{i}.self_attn.{k,v}_proj.weight` | [512, 2560] | `blk.*.attn_{k,v}.weight` 直コピー | DFlash2 `[1024,2560]` → shape 不整合 | Xavier |
| `layers.{i}.self_attn.o_proj.weight` | [2560, 6144] | `blk.*.attn_output.weight` 直コピー | DFlash2 `[2560,4096]` → shape 不整合 | Xavier |
| `layers.{i}.self_attn.{q,k}_norm.weight` | [256] | `blk.*.attn_{q,k}_norm.weight` 直コピー | DFlash2 `[128]` → shape 不整合 | ones |
| `layers.{i}.mlp.{gate,up,down}_proj` | [7680,2560]/[2560,7680] | shared expert + 頻出 11 routed expert の concat（`target_mlp_dense_init_layers` 相当） | DFlash2 `mlp.* [7680,2560]` **shape 一致・直コピー可** | Xavier |
| `layers.{i}.{input,post_attn}_norm` | [2560] | `blk.*.hc_attn_norm` 系とは別物（Student 独自 norm） | DFlash2 `input_layernorm/post_attention_layernorm` **直コピー可** | ones |
| `fc.weight` / `hidden_norm` | [2560,12800] / [2560] | （target に相当物なし） | DFlash2 `fc.weight`/`hidden_norm.weight` **直コピー可**（5-tap 融合を使う場合） | Xavier |
| `mtp_fusion.eh_proj` | [2560,5120] | target MTP 層の対応部（`mtp.cpp` の MTP 重み, 存在すれば） | — | Xavier + gate ゼロ |
| hidden_correction `{gate,up,down}` | [2560,5120]×2/[2560,2560] | — | — | Xavier + down ゼロ初期化 |
| embedding / lm_head | [248320,2560] | target `token_embd`/`output` **共有・凍結** | 同左 | 同左 |

**推奨**: Attention=QSA コピー（A）+ MLP=shared+top11 expert concat（A 準拠）+ norm 類=DFlash2 転用（B ハイブリッド）。

### 2.4 Attention 意味論の差異まとめ（重要）

| 項目 | Target QSA | DFly2 Student（設計） |
| :--- | :--- | :--- |
| Context K/V | 自層 `k_cache_/v_cache_` | **ペア層の KV をそのまま参照**（RoPE・Norm 済み FP16/INT8、Student は読むだけ） |
| Context 選択 | indexer: sink8 + top-64 + local32 タイル | **Index Share**: アンカー位置で target indexer が選んだタイル集合をそのまま借用（1 ステップ前の選択でも後続ブロック選択の ~90% をカバー、というのが DFly2 の計測根拠） |
| Block K/V | — | Student の k/v_proj（target 初期化）で anchor+mask 行のみ生成、context に連結 |
| RoPE | NeoX partial 64/256, θ=1e7 | **同一**（context K/V は target 側で RoPE 済みなので Student が RoPE するのは block K/V のみ） |
| Block 内 mask | 非因果（DFlash2 流儀。mask 埋めのため情報漏洩なし） | **因果 or 非因果を切替可能**。P0 proto は因果を既定（leakage 検証を厳密化） |

---

## 3. P1 Teacher Export フォーマット設計（4.97 TB 回避）

全 hidden・全 logits を保存する素朴設計だと `T × (48層×2560×2B + 248320×4B) ≈ T×1.2MB` → 4B トークンで ~4.97TB。**必要最小限だけを固定ストライド + 可変長インデックスで NVMe チャンク保存**する。

### 3.1 レコード設計（1 トークンあたり ~18 KB）

| フィールド | shape / dtype | B/token | 用途 |
| :--- | :--- | ---: | :--- |
| `token_id` | int32 | 4 | GT ラベル・埋め込み参照 |
| `position_id` | int32 | 4 | RoPE / doc 境界（doc_id と兼用可） |
| `anchor_flag` | uint8 | 1 | ブロックアンカー候補位置フラグ（stride サンプリングでも可） |
| `final_hidden` | [2560] fp16 | 5,120 | MTP fusion 用 target 最終層 hidden |
| `taps` [任意] | [5×2560] fp16 | 25,600 | DFlash2 式 5-tap 融合を使う場合のみ（`fc` 入力）。省略可 |
| `kv_pairs` | [3層 × 2(K,V) × n_kv=2 × 256] fp16 | 12,288 | ペア QSA 層 {15,31,47} の per-token K/V（RoPE・Norm 済みの cache 内容をそのまま吐く） |
| `sparse_idx_off/len` | int32×2 | 8 | `sparse_indices` 可変長領域へのオフセット+個数 |
| `sparse_indices` | [n_i] int32（トークン位置列、タイル展開済み） | ≤ 416 典型 | アンカー位置 p に対する indexer 選択トークン位置集合（104 タイル × 32 最大） |
| `teacher_topk_id` | [64] int32 | 256 | 教師ロジット Top-64 語彙 ID |
| `teacher_topk_logit` | [64] fp16 | 128 | 教師ロジット Top-64 値（fp32 でも +128B） |
| `teacher_residual_mass` | fp32 | 4 | top-k 外の残存確率質量 `1−Σtopk softmax` |

**合計 ≈ 18.2 KB/token**（taps 省略時）→ **8B トークンで ~146 GB**（4.97TB の ~3%）。taps を含めても ~195 GB。

### 3.2 チャンク/NVMe フォーマット

```
teacher_export/
  meta.json          # version, H=2560, paired_layers=[15,31,47], topk=64,
                     # indexer={tile:32, sink:8, topk_tiles:64, local:32}, vocab
  shard_00000.bin    # 65536 トークン/シャード（≈1.2 GiB）、追記のみ・mmap 可能
  shard_00000.idx    # 固定 256B ヘッダ + per-token レコードオフセット表（int64）
  ...
```

- ストリーミング: prefill チャンク（uka の 2048 トークン単位）終了ごとに `append_record()`。1 シャード = 65,536 トークンでローテーション。
- `sparse_indices` はタイル ID 列（int32, ≤128）として格納し、ローダ側で ×32 展開 + `≤ anchor_pos` フィルタ。これで可変長は ≤512B に収まる。
- 教師ロジットは prefill/decode 時の `d_logits_` から Top-64 + residual mass のみ保存（softmax 前の生ロジット値）。
- オンライン生成（uka エンジンに export フック追加, P1）かオフラインダンプ再生の両対応。

---

## 4. 学習目的関数（AngelSpec 準拠）

| 項 | 式 | 出典 |
| :--- | :--- | :--- |
| CE（ハードラベル） | `logZ − logit[gt]` per slot | `loss.py:_ce_from_logits` |
| D-PACE 位置減衰 | ブロック内オフセット `r` に `decay^(r−1)`（検証されるべき後続位置ほど重み減） | `loss.py:605`（`position_decay`） |
| Top-K KL | variant B: 全語彙 softmax のまま teacher top-k 上で `Σ p_T(log p_T − log p_S)` 集計 + residual mass 項 | `loss.py:_kl_variant_b` |
| LK loss | `TV = ½Σ|p−q|`、`λ = exp(−η(1−TV))`（η=3.0）、`LK = λ·KL + (1−λ)·TV`（teacher top-k 部分空間オプション） | `loss.py:lk_tv_kl_per_pos` |
| （将来）OPD | accepted/rejected 分離 + Schulman k3 逆 KL `exp(Δ)−Δ−1` + rejected 位置減衰 | `loss.py` OPD 部 |

合成: `L = w_ce·D-PACE-CE + w_kl·TopK-KL + w_lk·LK`（既定 1.0 / 0.5 / 0.5 を設計値とし sweep 対象）。

---

## 5. ブロック＆マスク仕様（P0 proto と一致）

- ブロック: `[E(x_anchor), E(mask)×5]`、位置 `pos_r = anchor_pos + r`（r=0..5）
- スロット r の予測対象: 位置 `anchor_pos + r` のトークン（r≥1 がドラフト候補、r=0 は補助）
- コンテキスト: `sparse_indices`（アンカーに対する target indexer 選択）∪ 強制 local、**かつ `context_pos ≤ anchor_pos`** を強制（未来コンテキスト混入を構造的に排除）
- ブロック内: `causal`（slot j を参照できるのは j ≤ r）または `bidirectional`（DFlash 本家互換）。両モードでブロック入力は anchor+mask のみ → 将来 GT トークンはいかなる経路でも入力に入らない

---

## 6. P1 以降の統合ポイント（uka 側）

- `UkaEngine` に `export_teacher` フック: prefill/decode で `k_cache_/v_cache_`（ペア層のみコピー）、`d_idx_tiles_`（選択タイル）、`d_logits_` Top-K、最終 hidden を NVMe shard へ追記
- 推論統合（P2+）: Student の context 参照 = `k_cache_q8_/v_cache_q8_` + `d_idx_tiles_` を直接 GPU 上で共有（KV Share はゼロコピーで実現可能。uka は既に `active_tiles` とタイル→物理位置の変換を持つ）
- `context_local_window`: uka の local 32 タイル (=1024 tok) が DFly2 の "local window" に相当
