# 低バッチ推論 P0 実装差分と実測

監査対象は `main` の `c3757bb`。統合仕様 `LOW_BATCH_RESEARCH_SPEC.md` の [1]〜[4] と追記を、対象コミットのコードと比較した。計測は Qwen3.8-Flash-Next-exl3、R9700（gfx1201）＋8060S（gfx1151）で実施した。結果の全行は [p0_profile_matrix.json](p0_profile_matrix.json) に収録した。

## 実装差分

| 仕様 | 項目 | 対象コミットの状態 | 実装根拠と残差 |
|---|---|---|---|
| [1] | EXL3 Trellis・Hadamard・Split-K | 実装済み | [exl3_ops.hip](../src/kernels/exl3_ops.hip) の `decode`、`launch_fused`、`pick_splits`、`launch`。圧縮重みから直接復号し、Split-K partial の縮約を行う。 |
| [1] | DecodeOnceReuseM・小 M のカーネル選択 | 部分実装 | MUL1 の `fused_part_rows<4/8>` は Split-K 経路で複数行に復号を再利用。ツリーの `gmoe_prep` / `gmoe_down_part` は expert ごとにまとめて実行する。個別行数・デバイス・形状・bpw に対する実測ベースの切替表は未実装。 |
| [1] | GFX 別の WMMA と再パック | 部分実装 | `launch` / `tiled_gemm` に gfx1201 FP8 と gfx1151 FP16 の経路がある。EXL3 のロード時 Wave32 native repack は未実装。[engine.cpp](../src/engine.cpp) の `launch_repack_q8_0_to_uka_q8` は GGUF Q8_0 用。 |
| [1] | ソフトウェアパイプライン・LUT・autotune | 部分実装 | `prefetch_tail` と現行タイル復号の先読み、および `UKA_SPLITS` 等の切替がある。リング深度、LUT と算術、LDS パディング、Split-K ごとのレイテンシ選択を組み合わせる autotune は未実装。 |
| [2] | HIP Graph と GPU 側 dispatch | 実装済み | [engine.cpp](../src/engine.cpp) の `build_m1_decode_graphs` と `run_exl3_m1_gpu`、[exl3_ops.hip](../src/kernels/exl3_ops.hip) の `m1_route`。通常 M=1 の二枚 GPU グラフと計算ステージ間のイベント依存がある。 |
| [2] | Gate/Up/SwiGLU/Down 局所融合 | 部分実装 | MoE stage の wrapper は Gate/Up の partial を作成し、別カーネルで縮約と SwiGLU を行う。Down と weighted sum にも別カーネルの境界と global scratch が残る。 |
| [2] | MoE モノカーネル・resident worker DAG | 未実装 | `record_exl3_m1_experts` 系と `verify_tree_exl3` は複数カーネルで進行する。WG 間の tile-level completion counter、ready queue、residency 制御は未実装。 |
| [3] | 厳密な greedy tree verify と commit | 実装済み | `speculative_step_tree` が target argmax に沿って分岐を採択し、`commit_tree_state` が採択パスの QSA/KV・GDN を反映する。線形 verify 側には `sample_verify_step` 系のサンプリング処理がある。 |
| [3] | 利得・expert 重複を考慮する動的ツリー | 部分実装 | [dforktree.cpp](../src/dforktree.cpp) の周辺確率・PMI スコアと、オプトインの `UKA_EXPERT_AWARE` による hot/cold 重み付き推定 union コストがある。[expert_aware_spec.hpp](../include/uka/expert_aware_spec.hpp) に footprint と lag overlap の集計がある。候補木ごとに実測 critical path を評価して幅を選ぶ統合最適化と確率校正は未実装。 |
| [3] | Verify 予算制御と stochastic tree | 部分実装 | 線形 DFlash2 の複数 verify 幅・burst 選択や [bandit_spec.hpp](../include/uka/bandit_spec.hpp) による方式選択がある。対象の DForkTree は幅指定と greedy 採択。一般の stochastic tree 採択・rollback 契約は未実装。 |
| [4] | 頻度ベース配置と hot/cold 並行実行 | 実装済み | [engine.cpp](../src/engine.cpp) の `load_hot_profile`、層ごとの binomial critical-path 期待値による VRAM 枠配分、および hot/cold の並行実行。 `--hot-uniform` は層ごとの枠を固定する。 |
| [4] | ルートトレースによる配置・複製・予測先読み | 部分実装 | 頻度の履歴と固定の hot/cold split がある。ローカル重み先読みのスケジューリング、replica 選択、trace 上の同時発火を用いる配置最適化は未実装。ファイル先読みはロード時に行う。 |
| [4] | activation・partial sum の GPU 間通信 | 部分実装 | [hip_runtime.cpp](../src/hip_runtime.cpp) の mapped coherent buffer と [engine.cpp](../src/engine.cpp) の二 GPU イベント依存がある。通常 M=1 の GPU dispatch とツリー verify で経路が異なる。シーケンス番号付き GPU mailbox 等の転送・同期方式比較は未実装。 |

関連ブランチでは、`65c7199` が行数別 fdot2、`79af2a6` が二 GPU 向け可逆 EXL3 repack と静的検証、`e499f7b` が DFlash2 の静的 cost LUT 選択を試している。上の実装状態は `c3757bb` に基づく。リパックの次段では `79af2a6` のレイアウトとビット比較を先に確認する。仕様追記に従い、EXL3 repack の検討範囲は FP16 fdot2 と現行量子化形式に限定する。旧 [RESEARCH_BACKLOG.md](RESEARCH_BACKLOG.md) には INT8 dot4 の実験履歴と、EVICT 直接移植を既存予算制御と重複と判断した記録がある。

## 計測条件

- ルーティングは `--kv-int8 --temp 0 --hot-uniform --hot-experts 400` と凍結プロファイルを使用。コード、日本語、英語を各 1 プロンプト、各幅で生成上限 64 トークン。M=1 は通常の二 GPU decode graph の router history、M=4/6/8 は DFlash2＋DForkTree の全候補行の router top-10。計測バイナリは既存同期点で ID を読む。48 層を層ごと・ラウンドごとに集計し、同じ expert ID でも層が異なれば別とする。overlap は `1 - unique / (global_M × 10)`。割合の分母は各層・各ラウンドの unique experts を足した値。
- GEMM は実チェックポイントから 5 射影を取り出し、各 GPU 上で個別に 30 回ウォームアップ＋500 回を HIP イベントで平均。GEMV は M≤8、WMMA は M≥8。gfx1201 の MUL1 M=16 では現行 WMMA API が FP8 経路を選ぶ。GB/s は `(trellis + suh + svh) / 時間` の論理重量帯域。単一の重みを繰り返す warm-cache 測定で、ハードウェアの DRAM 帯域や推論 TPOT の測定とは区別する。
- RTT は両 GPU をそれぞれ起点とする同期付き copy microbench。往路 5–80 KiB（FP16、H=2560、M=1〜16）に対して、復路を同サイズまたは FP32 相当の 2 倍（10–160 KiB）とした。hipMemcpyPeerAsync と pinned host staging を、各 30 回ウォームアップ＋500 回で測定。p50/p95 はホスト時計、GB/s は `(往路＋復路の論理バイト数) / p50`。verify 本体には mapped buffer を使う処理があり、この RTT に expert 計算・重み・実際の overlap は含まれない。

## Routing

| global M | ラウンド | unique 平均［最小–最大］ | local M=1 | 2 | 3 | 4 | 5+ | overlap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 189 | 10.00 [10–10] | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 4 | 69 | 27.03 [11–40] | 68.31% | 19.54% | 7.99% | 4.16% | 0.00% | 32.43% |
| 6 | 62 | 34.78 [12–58] | 61.10% | 20.49% | 9.13% | 4.92% | 4.36% | 42.04% |
| 8 | 55 | 41.22 [15–75] | 56.33% | 21.15% | 9.55% | 5.39% | 7.58% | 48.47% |

| global M | コード unique / overlap | 日本語 unique / overlap | 英語 unique / overlap |
|---:|---:|---:|---:|
| 1 | 10.00 / 0.00% | 10.00 / 0.00% | 10.00 / 0.00% |
| 4 | 27.01 / 32.47% | 27.01 / 32.48% | 27.06 / 32.36% |
| 6 | 34.94 / 41.77% | 34.26 / 42.90% | 35.08 / 41.53% |
| 8 | 40.41 / 49.49% | 41.21 / 48.49% | 41.76 / 47.80% |

3 プロンプトとも指定幅の verify ラウンドだけが観測された。M=8 の unique は平均 41.22。512 experts から独立一様に毎行 10 個を選ぶ場合の期待値 74.74 より小さい。観測した本数は短い文脈で得た 3 ケースの範囲を表す。

## 量子化 GEMM

セルは µs / 論理 GB/s。射影は MoE の layer 0 expert 0（gate/up/down は 2.5 bpw）と Dense（QSA q_proj は layer 3、GDN qkv は layer 0。いずれも 6 bpw）。GV は `gemv_f16`、W は `gemm_wmma`。

| GPU | 射影（N×K） | M=1 GV | M=2 GV | M=4 GV | M=6 GV | M=8 GV | M=8 W | M=16 W |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| gfx1201 | gate_proj 640×2560 | 11.38 / 45.5 | 12.09 / 42.9 | 11.97 / 43.3 | 13.67 / 37.9 | 14.61 / 35.5 | 201.68 / 2.6 | 21.21 / 24.4 |
| gfx1201 | up_proj 640×2560 | 10.42 / 49.8 | 11.19 / 46.3 | 12.04 / 43.1 | 13.67 / 37.9 | 14.58 / 35.6 | 201.62 / 2.6 | 21.23 / 24.4 |
| gfx1201 | down_proj 2560×640 | 9.50 / 54.6 | 10.28 / 50.4 | 11.24 / 46.1 | 12.91 / 40.2 | 13.97 / 37.1 | 58.86 / 8.8 | 13.32 / 38.9 |
| gfx1201 | q_proj 12288×2560 | 46.86 / 504.1 | 54.02 / 437.3 | 59.19 / 399.1 | 70.15 / 336.7 | 76.98 / 306.8 | 290.70 / 81.3 | 69.23 / 341.2 |
| gfx1201 | in_proj_qkv 10240×2560 | 40.73 / 483.3 | 44.96 / 437.9 | 48.46 / 406.2 | 56.66 / 347.4 | 63.05 / 312.2 | 274.96 / 71.6 | 60.89 / 323.3 |
| gfx1151 | gate_proj 640×2560 | 11.05 / 46.9 | 13.13 / 39.5 | 15.31 / 33.9 | 18.88 / 27.5 | 21.44 / 24.2 | 229.93 / 2.3 | 18.23 / 28.4 |
| gfx1151 | up_proj 640×2560 | 10.24 / 50.6 | 13.22 / 39.2 | 15.37 / 33.7 | 18.92 / 27.4 | 21.44 / 24.2 | 237.20 / 2.2 | 18.41 / 28.2 |
| gfx1151 | down_proj 2560×640 | 7.87 / 65.9 | 9.49 / 54.6 | 10.48 / 49.5 | 12.72 / 40.8 | 13.48 / 38.5 | 68.98 / 7.5 | 13.87 / 37.4 |
| gfx1151 | q_proj 12288×2560 | 86.30 / 273.7 | 100.56 / 234.9 | 113.61 / 207.9 | 138.26 / 170.9 | 158.25 / 149.3 | 419.49 / 56.3 | 234.20 / 100.9 |
| gfx1151 | in_proj_qkv 10240×2560 | 68.18 / 288.7 | 80.96 / 243.2 | 93.34 / 210.9 | 111.65 / 176.3 | 125.10 / 157.4 | 361.92 / 54.4 | 195.92 / 100.5 |

## 転送 RTT

両起点で peer access の照会と有効化が成功した。等サイズ往復の代表 6 点を示す。セルは p50 / p95 µs と論理 GB/s。全 16 点と FP32 相当の復路は JSON に収録した。

| M | 片道 KiB | R9700 起点 staging | 8060S 起点 staging | R9700 起点 peer | 8060S 起点 peer |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 236.1 / 275.9 · 0.043 | 237.0 / 298.6 · 0.043 | 184.4 / 226.0 · 0.056 | 184.3 / 216.5 · 0.056 |
| 2 | 10 | 237.7 / 273.9 · 0.086 | 238.1 / 287.5 · 0.086 | 186.2 / 217.4 · 0.110 | 186.4 / 266.3 · 0.110 |
| 4 | 20 | 48.4 / 49.0 · 0.846 | 48.8 / 160.5 · 0.840 | 191.0 / 242.4 · 0.214 | 191.2 / 268.6 · 0.214 |
| 6 | 30 | 51.5 / 160.7 · 1.194 | 51.5 / 167.4 · 1.193 | 192.9 / 243.7 · 0.318 | 193.2 / 242.4 · 0.318 |
| 8 | 40 | 54.4 / 166.0 · 1.507 | 54.6 / 193.5 · 1.499 | 194.9 / 227.0 · 0.420 | 195.1 / 259.2 · 0.420 |
| 16 | 80 | 187.1 / 201.3 · 0.876 | 186.9 / 253.0 · 0.877 | 202.9 / 227.1 · 0.807 | 203.1 / 253.8 · 0.807 |

staging の p50 はサイズに対して非単調で、対称な往復でも 5–10 KiB と 80 KiB で高い。この測定値には HIP API とストリーム待機が含まれる。転送の固定費用を単一の帯域値で近似すると、小さいメッセージのコストを捉えられない。

## rocprofv3

MoE gate の M=4 GEMV と M=16 WMMA で各 3 dispatch を収集。下表は主要計算カーネルを抜粋した中央値で、前後処理と縮約も JSON に収録した。 `VALUInsts` は wave あたりの平均。 `L2CacheHit` と `LDSBankConflict` は rocprofv3 の派生指標（%）。

| GPU | カーネル | Waves | VALUInsts | L2 hit % | LDS bank conflict % | VGPR / SGPR | LDS / scratch B |
|---|---|---:|---:|---:|---:|---:|---:|
| gfx1201 | fused_part_rows | 1600 | 0.00 | 0.00 | 0.00 | 64 / 128 | 8192 / 0 |
| gfx1201 | tiled_gemm | 320 | 0.00 | 0.00 | 0.00 | 40 / 128 | 8192 / 0 |
| gfx1151 | fused_part_rows | 1600 | 442.59 | 18.97 | 6.25 | 64 / 128 | 8192 / 0 |
| gfx1151 | tiled_gemm | 320 | 1363.00 | 56.95 | 65.42 | 40 / 128 | 8192 / 0 |

gfx1201 の派生 3 指標は全 uka dispatch でゼロを返した。別ジョブで raw の `SQ_INSTS_VALU` と `SQ_INSTS_LDS` もゼロだったため、欠測相当として扱う。gfx1201 の wave 数とコンパイラ資源情報を比較の手掛かりに使える。scratch 0 B は採取したカーネルの profiler metadata。WMMA 命令数と実測 occupancy は今回の収集対象外で、waves は dispatch 全体の合計。rocprofv3 は queue interception を有効にするため、GEMM の時間には別ジョブの非プロファイル値を使った。

## 次の検証順

1. **P1 — local M=1〜4 の MoE dispatch と fdot2。** global M=4〜8 で unique experts の 86.6〜95.8% が local M≤3。両 GPU の gate 射影で M=4 の GEMV は 12.0/15.3 µs、M=8 の既存 WMMA は 201.7/229.9 µs。現状の M=1 と Split-K 再利用を起点に、`65c7199` の行数別案を grouped verify の実際の expert 混在で比較し、デバイス・形状別に選択する。repack は別のアブレーションで評価する。
2. **P2 — expert union と target 実測コストを使うツリー幅選択。** M=4→8 で unique は 27.03→41.22 と 53% 増える一方、各ケースの draft 採択数/ラウンドはコード 2.15→3.20、日本語 1.83→2.88、英語 1.54→1.91。固定幅 4/6/8 と `e499f7b` の LUT を比較し、acceptance と hot/cold critical path の両方で幅を選ぶ。採択と state commit の一致を確認する。
3. **P3 — 同時発火を使う配置と mapped activation/combine の計測。** 8060S は QSA q_proj の M=4 が R9700 の約 1.9 倍だが、同じ M の down 射影は 8060S の方が速かった。転送時間にもサイズ依存性があり、GPU ごとの定数倍率や固定帯域だけでは配置コストを表しにくい。実際の mapped buffer 経路を計測し、expert の同時発火と転送固定費を配置に反映する。

P4 の局所融合は候補に残る。今回の microbench は layer 内の launch、global scratch、combine の寄与を分離していないため、期待リターンの上位 3 件には入れていない。上記の順は P0 観測からの検証優先度で、速度向上の実測値は別途必要。

## 再現手順とジョブ

作業ツリーのルートから実行する。作業先には新規の作業ディレクトリ（例: `${UKA_WORK_DIR:-./work}/p0-profile-matrix/`）を使う。次の例の `model` と `draft` にはチェックポイントの絶対パスを指定する。

```bash
work=${UKA_WORK_DIR:-./work}/p0-profile-matrix/repro
model=/path/to/Qwen3.8-Flash-Next-exl3
draft=/path/to/dflash2
rtk bypass mkdir -p "$work"
rtk bypass python3 scripts/p0_build.py "$work" > "$work/build.log" 2>&1
rtk bypass gpu-run --lease all --for 60 --queue
# 整理券が返った場合は gpu-run --lease-wait <ticket> --max 240 で取得を待つ。
routing_id=$(rtk bypass gpu-run all --detach -- rtk bypass bash scripts/p0_collect.sh "$work" "$model" "$draft" routing)
rtk bypass gpu-run --wait-job "$routing_id" --max 240
micro_id=$(rtk bypass gpu-run all --detach -- rtk bypass bash scripts/p0_collect.sh "$work" "$model" "$draft" micro)
rtk bypass gpu-run --wait-job "$micro_id" --max 240
counters_id=$(rtk bypass gpu-run all --detach -- rtk bypass bash scripts/p0_collect.sh "$work" "$model" "$draft" counters)
rtk bypass gpu-run --wait-job "$counters_id" --max 240
raw_id=$(rtk bypass gpu-run all --detach -- rtk bypass bash scripts/p0_collect.sh "$work" "$model" "$draft" raw-counters)
rtk bypass gpu-run --wait-job "$raw_id" --max 240
rtk bypass gpu-run --release
rtk bypass python3 scripts/p0_summarize.py "$work" "$work/result.json" \
    --routing-job "$routing_id" --micro-job "$micro_id" --counters-job "$counters_id" --raw-counters-job "$raw_id"
```

| 計測 | gpu-run Job ID | 結果 |
|---|---|---|
| ルーティング 3 ドメイン × 4 幅 | `af3e163ee0b27094ded3c35f830f6df1` | rc=0 |
| GEMM・RTT | `31d4e275d586a3e259c2abc0005fa963` | rc=0 |
| rocprofv3 カウンター | `eb70c55ba99119276db0155d7348be25` | rc=0 |
| gfx1201 raw counter 再確認 | `d7592bb848281896e1768c50ff669497` | rc=0 |
