# uka 技術調査バックログ（重複防止用）

> 対象リビジョン: `main@43d0c85`。最終更新: 2026-12-06。
> ここは「これから調べる候補」と「既に否定した仮説」を分けるためのメモである。性能値は測定条件つきで扱い、別 harness と比較するときは env・幅制御・グラフ有無を揃える。

---

## 1. 実装・調査の候補

| 優先度 | 技術 | 既知の根拠と注意 |
| :---: | :--- | :--- |
| **高** | Batch LM head `lmh_gemm_uka_q8_exact_t_argmax` | verify step あたり **1.42 ms**、約 **219 GB/s**。理論 floor は約 **0.49 ms**。vocab が大きいため row-tiling がこの shape には適合する可能性がある。ただし小さい N の harness 結果を production に外挿しない。 |
| **高** | `grouped_routed_gate_up/down` の stall 特定 | gate/up は verify で **125 µs/layer-step**、約 **269 GB/s**。DRAM floor は約 **53 µs**。重みの LDS staging と coalescingは既にあり、occupancy 8→4 waves は効果なし。rocprofv3 counter で `__syncthreads`・LDS・wave32 dot latency を切り分ける。 |
| **高** | Tree verify の稀な非決定的 flip | final matrix で tree-n6/en1 が 1 回だけ token 167 で flip。直後の同一条件 2 回は一致。main の pre-existing 問題の可能性が高いが、fixed tree strict parity が run-to-run で bit-stable か専用調査が必要。 |
| **中** | Batch `B=3/4` の自動 correctness matrix | Multi-session `B=1..4` は入ったが、B=3 batching、graph on/off、forced partial/full accept、post-rollback state の automated matrix は不足している。 |
| **中** | Single-Sequence Checkpoint Cache | QSA・MTP の確定 KV はヘッドごとに 256 KiB ページを共有。GDN・Conv1D・PLE・Indexer・DFlash2 ring・MTP の最終残差は個別に保存する。DFly2 はディスク保存対象外。実機での復元一致は要検証。 |
| **中** | XGrammar / constrained decoding | OpenAI Tool Calling は入ったが、JSON schema jump-forward と構文保証は未統合。server の実用性向上。 |
| **中** | QSA Index reordering / sparse attention | 選択 tile の順序・index reuse は未整理。QSA tile ID は layer/query 依存で、DFlash2 draft の事前選択と単純共有できない。committed-only handoff か GPU-resident selector が必要。 |
| **中** | Kernel fusion による launch 数削減 | Tree verify の HIP Graph 化は host-data 依存で全体を capture できない。回収できるのは kernel 数そのものを減らす fusion だけ。GDN fusion で -4,300 launches/48tok ≈ +0.8% が規模感の目安。 |
| **低〜中** | HIP launch bounds / cache-aware grouped GEMM | 個別カーネルの VGPR、occupancy、L2 reuse を実測で詰める候補。global scheduler 変更は否決済み。 |
| **低** | 学習ベース drafter | D3D 1.7B 級、SpecForge 蒸留、DraftExpert residual。学習コストが高く、現行 DFlash2 tree を超える条件を先に定義する。 |

---

## 2. 実装済み（再調査不要）

- Multi-Session Batching `B=1..4` + HTTP server（`23a2861`, `331513c`）
- Qwen4-35B-A3B `UD-Q4_K_M`、tokenizer fast-path、TreeWY verify、JA-NoZhLeak head（`fcabda0`, `efe27d4`, `585f80b`, `55ba87d`）
- Qwen4 `P3` Q5_K/IQ4_XS 重み再利用（`8dd4699`）と `P3-C` register-resident GDN commit（`43d0c85`）
- Vemloir 4.05 bpw H8、uniform hot=180、NG8 PLE streaming、measured EVICT LUT（`c399810`, `16dce08`, `70266bf`）
- native AMD runtime P0〜P5、HCQ/SDMA/5-kernel parity、dependency audit（`df69176`〜`698b287`）
- CTest labels `cpu-fast` / `cpu-integration` / `gpu-smoke` / `gpu-full` / `native-isolated`（`0ead11b`）
- OpenAI Tool Calling・`reasoning_content`・loopback default bind（`f69904b`, `68b2269`）

詳細な速度値は `docs/TECH_SUMMARY.md` に集約した。

---

## 3. Negative Results / Rejected（同じ失敗を繰り返さない）

### Speculative decoding / tree / drafter

- **`P0_MID_VERIFY_TREE_COMPACTION`: NO-GO。** 100 tok/s には 20.47 ms/round の削減が必要だが、oracle compaction でも 1.005 ms/round、strict practical rule の net gain は 0.003309 ms/round。gap は per-layer MoE serialization であり tree 圧縮では埋まらない。
- **`P1_CARRYOVER_DRAFTING`: NO-GO。** decode **-13.21%**、E2E **-12.60%**。en2 carryover commit tok/step は 2.68→2.63、採択率は 0.392→0.256。token 再利用数だけでなく質が悪化する。
- **Native `blk.40` MTP: NO-GO。** accepted length が 2.1〜2.45 tok/step に飽和し、depth 1〜4 の全 prompt で plain より低速。DFlash2 tree の代替にならない。embedded loader/forward は残っているが、速度目的で有効化しない。
- **DSpine ACI-Lite: NO-GO。** transfer space と replay 実験まで実装されたが、厳密出力を保った採用可能な end-to-end 改善を再現できず、main に入っていない。再挑戦するなら fixed Tree8/EVICT replay で先に非回帰を示す。
- **DFly2 checkpoint を tree verify drafter に使う案: NO-GO。** 既存 smoke checkpoint は top1≈0、val_accepted_length_proxy≈1.0、tensor 命名も DFlash2 流と不一致。engine 側 GPU forward も未実装。
- **EXL3 tree verify 全体の HIP Graph 化: NO-GO。** router pinned readback、per-layer expert bucketing、8060S cold expert stream sync、step-dependent pointer が残り、実質 MoE dispatch の device 化が必要。ROI なし。

### Placement / quantization / kernel scheduling

- **Vemloir learned `--hot-profile`: NO-GO。** uniform180 は plain 35.34 tok/s、P0 prefix 9/9。profile180 は 34.82 tok/s、P0 prefix 3/9。全 tested budget で prefill も遅い。hot/cold 分割は reduction order 上 bit-neutral でないため lossless replacement ではない。
- **`gcn-iterative-minreg` on Q8 GEMV: NO-GO。** `vmcnt(0)` 直列待ちで graph replay **+33.0%**。VGPR 削減より memory-level parallelism 維持が重要。
- **EXL3 `gmoe_prep` 1×16 expansion: NO-GO。** 出力 bit-exact でも R9700 **+6.73%**、8060S **+8.53%** の回帰。
- **Q4_K grouped MoE の空 CTA 削減: NO-GO。** 理想条件でも graph replay 改善は最大 **3.77%**。既に展開済みブロックを route 間共有している。
- **quantized-activation `sudot4` batch UKA_Q8: NO-GO。** harness では 808 GB/s だが maxdiff 0.275 で strict parity を破壊する。uka は lossless を優先する。
- **batch UKA_Q8 row-pair tiling: NO-GO。** cold-cache harness では +36% でも、production shape では N=4096 が +31%、N=512 が +78% 悪化。harness shape 65536 は production に存在しない。
- **W4A4 INT4 WMMA: NO-GO。** perplexity 3.77→5.45。
- **超低ビット KV cache（KIVI/TurboQuant）: NO-GO。** 256K INT8 でも 3 GiB。R9700 では展開コストが効く。
- **既存 Q4_K のロスレス圧縮: NO-GO。** 3.8% しか縮まない。

### GDN / recurrence

- **GDN Verify parent-state cache: NO-GO。** bit-exact でも graph median +0.1%、GGUF B=2/4 は +8.6/+6.4%。読み出し削減が依存律速を改善しない。
- **TreeWY strict Verify/Commit replacement: NO-GO。** conv 履歴は 8/8 一致でも Verify output と確定 state は 0/8 一致。演算順差を厳密経路に入れられない。
- **GDN fused scan だけで大改善を期待する案: 条件付き。** fusion は有効だが measured end-to-end gain は小さい。kernel 数削減の一部として扱い、単独で大きな speedup を仮定しない。

### Long-context retrieval / PHOTON

- **PHOTON-DFlash2 online retrieval: experimental_hold / main 未merge・experimental branch では default OFF。** 256K host-pinned KV offload で +7.26%、別 spot で +9.5% が観測されたが、unseen 33K holdout の hierarchical virtual mean decode gain は **+2.79%**。suffix/n-gram virtual は **+2.75%**。採用条件の 5%超えを満たさない。
- **oracle を online の証拠に使わない。** oracle virtual は +5.30% でも online selectors は low-relevance control で回帰し、archive prompt は fallback 後の all-step overlap が 7.1% まで落ちた。
- **host-pinned KV offload は experimental branch に実装済みだが限定的。** 256K/150 hot expert で pinned host K/V 10,240 MiB、VRAM residual 0.103 GiB。長文脈 capacity を可能にする技術であり、既定速度改善ではない。

### Runtime / memory transfer

- **AsyncEP / ZeRO-Prefill 型 cold weight streaming: NO-GO。** OCuLink 実測 7.23 GB/s が壁。
- **`hipMallocManaged`: NO-GO。** 4.3 s/GiB、XNACK 非対応。
- **HSA/AQL 直接 packet synchronization: NO-GO。** `WriteValue32/WaitValue32` で大部分を回収済みで、実装負担に合わない。native runtime 研究は KFD/PM4/SDMA/HSACO の監査可能な範囲に限定する。

### その他

- **DoSA: NO-GO。** 128K では Indexer が既に 1〜2 秒で、効果 <1%。
- **AMD monokernel / continuous batching + unified radix cache / lookahead decoding / CacheBlend: NO-GO。** 移植負担が大きい、または GDN recurrence と非整合。
- **Universal Assisted Generation: 不要。** 公式 DFlash2 を使う。
- **D3D 8B 級学習・MagnumQuant・PuzzleMoE・R4NX・CurveTQ: NO-GO。** 学習コストまたは専用 weight conversion が過大。
- **EVICT 直接移植: 不要。** 既存 Adaptive Verify Budget + BanditSpec と重複。Vemloir 向けには measured LUT を使う。
- **XDNA2 NPU: 参考のみ。** 現在の導入予定なし。

---

## 4. 実験ルール

1. **strict parity を先に証明する。** token-ID 完全一致なしの speedup は採用しない。近似が必要なら別 mode とし、既定化しない。
2. **harness shape を production shape と混同しない。** cold-cache microbenchmark、単一 kernel、microsecond copy benchmark、E2E tok/s は別の値として書く。
3. **tree benchmark は env を固定する。** `UKA_BANDIT_SPEC` と `UKA_TREE_EVICT` の有無で同じ固定 tree でも約 20% 変わる例がある。
4. **negative result の再検証は差分駆動で行う。** 失敗理由（serialization、bit-neutrality、latency-bound、shape mismatch）を直接除去しない変更は再測定しない。
