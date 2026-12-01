# EXL3 RDNA4 Offline Repack 監査・設計メモ（GPU 不使用フェーズ）

作成日: 2026-12-02  
対象 worktree: `exl3-offline-repack`  
範囲: 既存実装監査、可逆レイアウト設計、CPU round-trip / bitwise decode 検証、静的 ISA 比較。GPU 実行・`gpu-run`・`main` マージは行っていない。

## 1. 結論

1. 現在の `uka` には EXL3 チェックポイントを GPU 向けに offline repack する実装はない。`Exl3Checkpoint::matrix()` が返す mmap view を、`pack_matrix()` / projection upload が `trellis, suh, svh` の順に無変換で device 用連続領域へコピーしている。
2. ただし「Lane-local Bitstream」は既に EXL3 の論理 bitstream に存在する。重み index `i` は `lane = i / 8, j = i % 8` で配置され、各 lane が 8 個の連続 state を担当する。したがって lane 単位へ並べ替えるだけの repack は現行形式との重複であり、新規効果はほぼない。
3. 非重複の改善余地は tile 順にある。現行 GEMV の 1024-thread block は、1 回の K step で 4 個の K residue × 8 個の 16-output tile = 32 個の 16x16 tile を同時に読む。native tile 順 `[kt][nt]` では 8 tile ごとの連続 run が N 方向 tile row 間で分断される。これを 4x8 tile の wave32 superblock として連続配置するのが本プロトタイプである。
4. CPU 検証では、repack -> inverse repack が byte 完全一致し、repack 配置を直接読む host decode が native decode と float bit 完全一致した。圧縮 payload 長は同一で、padding・header・二重保持・再量子化はない。
5. gfx1201 の静的 ISA では、MUL1 unsplit fused GEMV と同じ kernel 本体に対して、tile ordinal/stride だけを変えた probe が VGPR -3、SGPR -3、spill 0 維持、static instruction count 約 -0.8%〜-3.8% だった。主効果は命令数削減ではなく、K stream の連続性改善と見るべきである。
6. まだ GPU 実行 bitwise 検証も性能測定もない。特に probe は production dispatch に接続していない unsplit compile-time prototype であり、現時点では採用判定できない。

## 2. 既存実装の監査

### 2.1 ロードと配置

- `Exl3Checkpoint::matrix()` は safetensors の `<prefix>.trellis/suh/svh` を検査し、shard 内 mmap への pointer を返す。`trellis` は `[K/16,N/16,words]` rank-3 tensor として扱われ、`words = 8 * bits_x2`。
- projection upload は quantization matrix ごとに `trellis -> suh -> svh` を連続 copy する。MoE expert も `pack_matrix()` が gate/up/down の各 payload 同じ順で連続領域へ詰めるだけで、bit や tile の並びは変えない。
- したがって device 上のレイアウトは checkpoint native と同じであり、host 側 staging を除く恒久的な CPU/GPU 二重保持も新たにはない。
- GGUF `UKA_Q8` 用 repack は別形式・別経路であり、EXL3 trellis repack ではない。

### 2.2 native trellis 形式

論理 bitstream は tile 内で 256 weight の state を `i = 0..255` の順に保持する。host decoder では physical halfword index が `(pos / 16) ^ 1` となり、16-bit halfword pair の交換を伴う。weight index と matrix tile 内位置の関係は次の通り。

```text
lane = i / 8
j    = i % 8
k_sub = (lane % 4) * 2 + (j & 1) + (j & 2) * 4
n_sub = lane / 4 + (j & 4) * 2
```

このため lane は 8 個の連続 state/weight を論理的に所有する。現行 GPU kernel の `LaneCodes` / `KPipe` / `WinCodes` もこの構造を前提に、lane ごとの rolling window を register ring で prefetch している。

### 2.3 現行 kernel が既に持っている最適化

- Wave32 内 128 点 Hadamard を GEMV に融合済み。
- LDS staging を避け、trellis window を register ring で prefetch 済み。
- `fdot2` 用に adjacent state pair を decode 済み。
- M>1 では 4/8 row で trellis decode を共有済み。
- gate/up pair fusion、Expert-Union grouped MoE、split-K reduction が既にある。

したがって純粋 repack で Trellis state update、codebook lookup/decode、Hadamard、dot product の演算そのものは削減できない。期待できるのは memory ordering、アドレス計算、prefetch locality のみである。

### 2.4 アクセス上のボトルネック候補

`project()` の 1024-thread block は 32 wave で構成され、

```text
K residue = (wave / 8) * 16
output 16-tile = wave % 8
```

を担当する。1 回の loop は 64 K elements 進むので、同時に必要なのは `4 x 8 = 32` 個の 16x16 tile である。native では各 `kt` について 8 個の `nt` は連続だが、4 個の `kt` row は `N/16` tile 離れている。64 K step ごとの tile stride は DWORD 単位で `rows * bits_x2` に相当し、N が大きいほど不連続になる。

例えば MoE gate/up (`N=640`, 2.0 bpw, `bits_x2=4`) では、64 K step あたり native stride は約 10 KiB、repack 後の superblock strideは 2 KiB である。`N=128` だけの特殊ケースでは native 順が既に gfx1201 superblock 順と一致し、今回の gfx1201 permutation は identity になる。

### 2.5 過去・上流との重複

- upstream exllamav3 `moe_mul1`（調査 revision `b1adc57`, 2026-12-01）は CPU worker 向けに group-8/group-2 banding と AVX2 planar dword/halfword repack を持つ。これは CPU SIMD の gather/register 配置向けであって、RDNA GPU kernel の layout ではない。
- SelfRef `exllamav3-rdna`（調査 revision `29df162`）は split-k、raw buffer load、register prefetch ring、`v_sad_u8` / `v_dot2`、direct tile word load などを持つが、RDNA kernel の B tile address は native `[k_tile][n_tile]` 形式で、GPU 重みの offline repack は見当たらない。
- `exl3-rdna4-recipe`（調査 revision `d8c5c74`, 2026-11-17）の gfx12 WMMA GEMV patch は、decode 後 FP16 tile を wave-local LDS で gfx12 WMMA fragment order に並べ、M<=32 で decode reuse する。圧縮 trellis payload 自体の offline repack はなく、patch 内検索でも tile-major/wave-major 変換や gate/up compressed interleave は見当たらない。なおこの参考実装自身も WMMA accumulation order により fdot2 と「rounding では一致するが bit-for-bit ではない」と明記している。
- 本 repo では `aa3cf65` に opt-in MUL1 INT8 dot4 GEMV の履歴があるが、今回の仕様で INT8/dot4 は除外対象であり、現行 HEAD の採用経路でもない。gfx1201 M>=16 の FP8 WMMA 経路は重み・activation を追加量子化する近似経路なので、厳密 lossless を要求する本設計の対象外とした。
- `docs/RESEARCH_BACKLOG.md` の見送り済み項目に EXL3 offline repack 自体はない。ただし `UKA_Q8` INT8 WMMA revert、超低ビット化、重み転送系の却下とは独立に判断する必要がある。

## 3. プロトタイプ layout

### 3.1 共通制約

- payload byte 数は native と完全一致する。
- tile 内 bitstream、suh、svh、Trellis state、codebook、Hadamard は変更しない。
- metadata/header を payload に埋めない。arch は実行時コンパイル済み kernel 側が知る。
- repack は load 時 1 回だけ行い、device 上には repack 後 1 系統だけを保持する。
- 変換は tile 単位の permutation なので完全可逆である。

### 3.2 `Gfx1201Gemv`

対象は現行 fdot2 GEMV の 32-wave block。`ktiles = K/16`, `ntiles = N/16` として、logical tile `(kt,nt)` の repacked ordinal を次で定義する。

```text
kg = 4, ng = 8
ksb = ktiles / 4
index = ((nt / 8) * ksb + (kt / 4)) * 32
      + (kt % 4) * 8
      + (nt % 8)
```

- `(kt%4)*8 + nt%8` は現行 block の `wave = (wave/8)*8 + wave%8` と一致する。
- output 128 行 block 内で K 方向が連続し、superblock 自体は `32 * 16 * bits_x2 = 512 * bits_x2` byte。tile payload base が揃っていれば padding なしで superblock alignment も得られる。
- kernel 側では `base` が 128-aligned K boundary なので、初期 tile ordinalは次の線形式に落ちる。

```text
tile = (n / 128) * (K / 2) + base / 2 + wave
step = 32 tiles per 64-K iteration
```

### 3.3 `Gfx1151Wmma`

gfx1151 は FP16 WMMA fragment が gfx1201 と異なり、現行 `tiled_gemm` は 8 wave が同じ 16-output tile の異なる K slice を受け持つ。この K-stream を優先し、8 個の連続 `kt` を 1 組にする。

```text
kg = 8, ng = 1
ksb = ktiles / 8
index = (nt * ksb + kt / 8) * 8 + (kt % 8)
```

gfx1151 側 CPU round-trip / direct decode も同じく bitwise PASS だが、今回の GPU probe は gfx1201 GEMV 用のみである。gfx1151 WMMA へ直接接続する kernel は未実装である。

### 3.4 採用しなかった変換

- **Lane-local bitstream の再配置**: native の論理 bitstream が既に lane-local なので、bit permutation 自体は重複。half rate で lane boundary を byte/word alignment させるには padding か重複が必要で、圧縮率維持に反する。
- **DWORD/Halfword swizzle の正規化**: `(pos/16)^1` を canonical order に変えれば読みやすくはなるが、現行 `KPipe` は既に native order を直接処理しており、decode 命令が減る根拠がない。今回は tile payload を無変更に保った。
- **WMMA fragment の事前 materialize**: FP16 fragment を保存すると圧縮重みの 16 倍級の展開になり、圧縮率維持と二重保持禁止に反する。fragment は decode 後に on-chip で作る必要がある。
- **Gate/Up tile interleave**: expert 内では既に gate/up/down が近接している。fused pair grid は blockIdx.x で matrix を分けるため、superblock interleave が必ず locality を改善する根拠はまだない。2 base pointer / stride 契約が必要で逆変換も複雑になるため、今回の bitwise prototype には入れていない。次段階で gfx1201 single-matrix layout の効果が確認できた場合だけ検討する。

## 4. 実装

追加・変更した主要部分:

- `include/uka/exl3.hpp`
  - `Exl3RepackLayout::{Gfx1201Gemv,Gfx1151Wmma}`
  - `exl3_wave32_repack()` / `exl3_wave32_unrepack()` / `exl3_wave32_dequantize()`
  - compile-time probe launcher `launch_exl3_wave32_repack_probe()`
- `src/exl3.cpp`
  - native decode implementationを tile index callback 対応に共通化
  - 上記 2 layout の permutation / inverse permutation / direct decode
- `src/exl3_repack_test.cpp`
  - CPU-only test executable
- `src/kernels/exl3_ops.hip`
  - `KPipe` に compile-time `Repacked` addressing mode
  - production ではない unsplit probe kernel `fused_wave32_repack_probe`
- `CMakeLists.txt`
  - host-only `uka-exl3-repack-test`

`exl3_wave32_dequantize()` は validation 用の host reference であり、runtime が dense weight を作る意味ではない。production integration では repack 後の compressed payload を upload し、対応 kernel が直接読む必要がある。

## 5. CPU 検証結果

`uka-exl3-repack-test` は 32 case を実行した。

- layouts: `Gfx1201Gemv`, `Gfx1151Wmma`
- rates: `bits_x2 = 3,4,5,6,7,8,12`（1.5〜4.0 bpw + 6.0 bpw）
- codebooks: MUL1 全 rate、MCG / ThreeInst は代表 case
- shapes: 128x128、384x256、codebook variant 256x128
- trellis pointer は先頭 1 byte ずらしの unaligned view

結果:

```text
exl3-repack-test: PASS (32 cases: inverse byte equality + direct decode bitwise equality)
```

検査内容:

1. repacked byte count == native byte count
2. repack -> unrepack == checkpoint bytes（byte memcmp）
3. repack layout direct decode == native `exl3_dequantize()`（float vector の byte memcmp）
4. gfx1201 / gfx1151 の explicit tile ordinal contract
5. short payload、corrupt native size、非 128 倍数 rows の reject

## 6. クリーンビルドと既存 CPU テスト

`/path/to/work/exl3-offline-repack/build` で build directory を削除してから、`-DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc` 付きで再 configure し、全 115 target を Ninja build した。最終結果は `build_rc=0`、`warning:` 0 行、`error:` 0 行である。

warning 0 にするため、本題と独立な既存 warning も最小修正した。

- `dfly2_qsa_ops.hip`: reduction の signed/unsigned comparison を明示 cast
- `qwen4_ops.hip`: inner switch に unreachable default、tile stride比較を `size_t` に統一
- `engine.cpp`: 未使用 `hc`
- `tree_singlepass_test.cpp`: shadow されていて使われない `BASE` 定数を削除

GPU を使わず実行できる 14 個の test binary をすべて実行し、全件 PASS した。

```text
uka-exl3-repack-test          PASS
uka-suffix-test               PASS
uka-bandit-test               PASS
uka-dforktree-test            PASS
uka-expert-aware-test         PASS
uka-hybridspec-test           PASS
uka-ckpt-test                 PASS
uka-dfly2-export-test         PASS
uka-shared-head-export-test   PASS
uka-dfly2-loader-test         PASS
uka-dfly2-forward-test        PASS
uka-vision-dflash-opt-test    PASS
uka-targetrows-unispec-test   PASS
uka-draft-calib-test          PASS
```

HIP runtime を必要とする test binary（`uka-exl3-test`, `uka-sample-test`, `uka-gdn-verify-test`, `uka-lmhead-test`, `uka-treewy-gdn-test`, `uka-tree-qsa-ple-test`, `uka-tree-singlepass-test` など）は今回の条件に従って実行していない。`scripts/uka_check.py --full` は GPU gate なので実行していない。

## 7. gfx1201 静的 ISA 比較

比較対象は MUL1 (`Exl3Codebook=1`) の unsplit fused GEMV。`scripts/rdna4_spill_audit.py` の object scan と `/usr/bin/llvm-objdump` の mnemonic countを使用した。GPU は実行していない。`native_insns` / `repack_insns` は static instruction count であり、dynamic instruction count ではない。

| bits_x2 | native VGPR | repack VGPR | native SGPR | repack SGPR | native insns | repack insns | spill |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 3 | 57 | 54 | 33 | 30 | 628 | 614 | 0/0 |
| 4 | 58 | 55 | 33 | 30 | 621 | 616 | 0/0 |
| 5 | 57 | 54 | 33 | 30 | 628 | 614 | 0/0 |
| 6 | 57 | 54 | 33 | 30 | 628 | 614 | 0/0 |
| 7 | 57 | 54 | 33 | 30 | 628 | 614 | 0/0 |
| 8 | 46 | 43 | 33 | 30 | 585 | 563 | 0/0 |
| 12 | 73 | 70 | 33 | 30 | 680 | 657 | 0/0 |

補足:

- LDS は両方 10240 byte、scratch/private spill は両方 0。
- occupancy 推定は rate 3〜7 で native 8 / probe 9 waves/SIMD、rate 8 で両方 10、rate 12 で native 6 / probe 7。
- probe は unsplit 限定で production launch から呼ばれない。split path、project_rows、MoE fused kernels への展開は未検証。
- static count の差は小さい。性能効果は memory ordering 側にあり、GPU で実効帯域と tok/s を測らない限り採否は決められない。

## 8. 次の検証手順（GPU 許可後）

1. `fused_wave32_repack_probe` を split path に拡張し、native `launch_exl3_gemv_f16` と同一入力で bitwise 比較する。
2. `project_rows` / MoE gate-up/down path に layout flag を伝播し、M=1/2/4/8/16 で logits、routing、state、生成 token を比較する。
3. repack 時間、VRAM 使用量、実効帯域、L2 hit、VGPR/Occupancy を測定する。特に `N=640` MoE と large-N lm_head/attention を分ける。
4. gfx1151 では `Gfx1151Wmma` を読む tiled WMMA prototype を別途作り、gfx1201 と混同しない。
5. Gate/Up interleaveは single-matrix layout の効果が確認できた場合のみ、2-matrix descriptor を設計する。
