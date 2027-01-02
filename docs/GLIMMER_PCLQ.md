# Glimmer 1.5 30B PCLQ on AMD

By default this optional backend combines the plain 4.00 bpw PCLQ decoder (including its own
norms) with the matching Muse-Glimmer-1.5-30B-INT4 token embedding, LM head,
text configuration and tokenizer. The INT4 boundaries differ from the BF16
boundaries used by the publisher. Pass `--pclq-bf16 DIR` to load
`model.language_model.embed_tokens.weight`, `model.language_model.norm.weight`
and `lm_head.weight` from the indexed BF16 shards instead. Only the two
shards containing these tensors are required. The decoder cache stays the same.
The head uses BF16 weights with FP32 activations and accumulation. The 4.00 bpw path does not use a polish overlay. Z2 uses the 2.00 bpw overlay during packing.
The checkpoint is never modified. The reference for exactness uses the same
boundaries and the same KRT activation quantization.

## Dependencies and build

Use the prepared KRT split-wave16-32 tree (including its generated AMD headers,
Python modules, CPU transcode library and official table), HIP, g++, OpenSSL
development headers, NumPy and CPU PyTorch. Point KIT, PCLQ and BASE at the kit,
the PCLQ directory and the INT4 directory respectively. Use an absolute path for
CACHE outside the model and kit trees. The local cache must be trusted, belongs
to this build, and must be regenerated if inputs or layout change. The build
uses the external kit under its own LICENSE and NOTICE (Kumiko Runtime,
Copyright 2026 Altena Works). The normal uka build has no KRT dependency.

```sh
cmake -S . -B build/pclq-hip -G Ninja -DCMAKE_CXX_COMPILER=hipcc \
  -DUKA_HIP_ARCHS='gfx1201;gfx1151' -DUKA_PCLQ_KIT="$KIT"
cmake --build build/pclq-hip --target uka uka-glimmer-run uka-pclq-pack uka-pclq-audit
```

## Conversion and verification

Run from the uka root. Pass any required Python environment through gpu-run.
Reserve 48 GB free before conversion. The packer reads each archive projection,
checks the official CPU decode, builds the cold Hybrid7 layout and dense INT8
control, and checks recovered bytes, activations, scales, INT32 partial sums and
FP32 outputs on the selected GPU. Only a complete run writes the ready marker.
A failed output directory is never resumed. For each detached command, wait
for the returned ID with `gpu-run --wait-job ID --max 240` until the result is
no longer 3. Stop on any failure. Release the lease even on error.

```sh
gpu-run --lease r9700 --for 60
gpu-run r9700 --detach --timeout 7200 -- env OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  python3 -Bu scripts/glimmer_pclq_pack.py --kit "$KIT" --model "$PCLQ" \
  --pack build/pclq-hip/pclq-krt/uka-pclq-pack --out "$CACHE"
# Wait for successful completion before submitting the next job.
gpu-run r9700 -- build/pclq-hip/uka-pclq-audit "$CACHE"
gpu-run r9700 -- build/pclq-hip/uka-glimmer-run --model "$BASE" --pclq-cache "$CACHE" \
  --chat --reasoning-effort low --prompt-text 'What is the capital of France?' --print-text --max-new 128
gpu-run --release
gpu-run --status
```

The loader checks the checksum, shape and aligned size of each Hybrid7
projection. Each projection must use less than 5 bits per decoder weight.
On gfx1201 the loader factors out fixed bit planes and their complements
to build a Rank32 table on the device. The conversion uses temporary prefill
storage and keeps Hybrid7 when the new projection would exceed the limit.
The on-disk files stay unchanged. The gfx1151 path keeps Hybrid7 for 4-bit caches.

For Z2 on gfx1151, eligible projections use the Wave32 layout at upload.
This enables grouped and gated decode and four-row verification. Prefill
reuses WMMA fragments with the gfx1151 accumulator layout. Both CLI and
server host-controlled speculation honor the plain prefill chunk size.
Use the same `--chunk` for both paths when checking greedy parity.
On gfx1151, compatible PCLQ models also fuse residual normalization and
Q/K processing and select greedy verification IDs on the GPU under host control.
See the [8060S parity checks](measurements/glimmer-pclq/unified/gfx1151-fix.md)
and [bandwidth measurements](measurements/glimmer-pclq/unified/gfx1151-roof.md).

For a deployment cache containing only Z2 projections, run
`uka-pclq-audit "$CACHE" --z2-reference` inside the leased GPU job.
This requires all 416 projections to use the transformed layout and
compares them to the original Z2 decoder. It does not test the offline
conversion from Hybrid7. Omit the flag to audit against Hybrid7.

The audit reads all 416 original Hybrid7 projections again and compares
individual GEMVs against 17 and 65 prefill rows, including partial WMMA
tiles. It checks restored signed bytes, quantized inputs, scale bits, INT32
partial sums and FP32 output bits. It exercises separate and grouped paths
for eligible layers, the 2-, 4- and 8-row verification kernels and eligible
16-row integer WMMA kernels.

Single-token decoding uses a graph. Eligible Rank32 projections fuse
the dot products and ordered scale reduction. Projections sharing a source
can use one grid while retaining separate rotations, quantized inputs and
scales. For width 3, one target pass verifies the anchor and three proposals.
The four target rows share the decoding of each 64-weight segment. Wide
verification can feed reconstructed values directly into integer WMMA.
The BF16 head shares reads for the fixed draft and target widths while
preserving the FMA and wave reduction order for each row. The packed
head stores every sign and mantissa bit and uses exact exponent codes.
Values outside that range use their original 16-bit words. If any row
needs more than 30 exceptions, normal decoding keeps the full BF16 head.

Block prefill expands one projection at a time. Two Hadamard passes feed
signed integer WMMA with a separate INT32 accumulator per scale block.
The gfx1201 path reuses verification storage for packed activations
when processing large tiles. It preserves the original multiplication
order and sequential FP32 accumulation over K blocks. The PCLQ assistant
uses a sliding KV buffer with absolute positions. Only committed target
features append to its history.

Keep a single host thread per model. PCLQ excludes CPU inference and HCP.
See the [R9700 measurements](measurements/glimmer-pclq/bf16.md) for the
prompt IDs, matched comparisons, resource checks and test scope.

## Selecting a GPU runtime

With `--pclq-cache`, the `uka` launcher defaults to HIP. To run Glimmer on
the direct KFD queue, pass `--backend native` or start `uka-native`. The
launcher replaces its process image before opening a GPU context. Keep the
launcher and its matching `uka-glimmer-run*` workers in the same directory.
The Native worker uses the existing PM4 runtime and can replay a single-device
chain of captured kernels as a fixed indirect buffer (IB). Uncaptured
dispatches still go to the same runtime. Set `UKA_NATIVE_PERF=1` for replay
counts and `UKA_NATIVE_HCQ=0` to disable fixed IB replay for diagnosis.

The optional `--backend aql` worker submits HSA kernel-dispatch packets
through a ROCr queue. It requires the HSA headers and runtime. To include it,
append `-DUKA_GLIMMER_AQL=ON` to the CMake configure command. HIP, KFD and
AQL use separate processes. Neither direct worker links the HIP runtime.
The direct workers serve one GPU and one submitter. Device ordinal 0 denotes
the selected GPU. KFD reads kernel topology independently of HIP visibility,
so set `UKA_GLIMMER_NATIVE_ARCH=gfx1151` explicitly when the lease is for
the 8060S. The KFD default is `gfx1201`. For the local two-card setup,
`scripts/glimmer_pclq_matrix.py --arch gfx1151` sets this variable and
samples card2. Run it under `gpu-run igpu` with the usual matrix arguments.

Build the desired audit and unit-test tools explicitly. With the R9700
leased and the model variables above set, a KFD run uses the same cache.

```sh
cmake --build build/pclq-hip --target uka uka-native uka-pclq-audit-native uka-glimmer-gpu-test-native
gpu-run r9700 -- build/pclq-hip/uka-glimmer-gpu-test-native
gpu-run r9700 -- build/pclq-hip/uka-pclq-audit-native "$CACHE"
gpu-run r9700 -- env UKA_GLIMMER_NATIVE_ARCH=gfx1201 build/pclq-hip/uka \
  --backend native --model "$BASE" --pclq-cache "$CACHE" --pclq-bf16 "$BF16" \
  --drafter "$ASSISTANT" --draft-width 7 --max-seq 2048 --max-new 256 \
  --chat --prompt-text 'How does a camera focus?' --print-text
```

For ROCr, build `uka-pclq-audit-aql` and `uka-glimmer-gpu-test-aql` and
select `--backend aql` through `uka`. A missing worker is an error.
Use the same backend flag with the parity script below to check the
reported executor as well as both ID sequences.

## GPU-controlled DFlash-2 (experimental)

For greedy CLI generation on the R9700 with the PCLQ decoder, INT4 or
a packable BF16 head and the matching assistant, add `--gpu-spec`. The flag defaults
to adaptive widths. Pass `--draft-width 3`, `7` or `15` to compare a fixed
policy on the same path. Omit `--gpu-spec` for ordinary host selection,
including the existing time-based `--draft-width auto`. HTTP, sampling
and the 8060S use the ordinary paths. The experimental
option rejects unsupported configurations.

With the ROCr worker built and the R9700 leased, run the following
command to let the GPU publish the next verified round.

```sh
gpu-run r9700 -- build/pclq-hip/uka --backend aql --model "$BASE" \
  --pclq-cache "$CACHE" --pclq-bf16 "$BF16" --drafter "$ASSISTANT" \
  --gpu-spec --draft-width auto --max-seq 2048 --max-new 256 \
  --chat --prompt-text 'How does a camera focus?' --print-text
```

The device starts at width 3. Two consecutive full blocks move it to 7
and a full block of 7 moves it to 15. A wide block with fewer than four
accepted proposals goes back to 3. At width 15, four accepts select 7
and five or more retain 15. Five consecutive misses at width 3 enter
plain decoding for eight steps. Failed probes double that interval up to
64 steps. Remaining KV space can reduce the actual width. The target
checks every proposal and determines the next anchor. Each step rolls
back the rejected target KV rows, appends only the committed assistant
history and observes the normal EOS and output budget. The last block
can verify more tokens than are emitted.

The graph contains draft selection, target verification, prefix acceptance,
rollback and history update. On HIP and Native KFD the host reads one
8-byte route per round to launch the indicated graph. It makes no width
decision. On ROCr AQL the host submits a bootstrap once per group of up
to 256 rounds. The GPU selects a validated command list and writes its
packets to a dedicated HSA queue. A terminal completion returns control
for the result or the next group. An invalid route or failed submission
ends the request with an error. Prefill, graph setup and final readout
still involve the host.

The `gpu-spec` output reports rounds, host handoffs and route bytes. These
bytes exclude setup, counters, generated IDs and optional diagnostics.
The AQL worker also prints the GPU queue packet count per group to stderr.
Set `UKA_GLIMMER_GPU_TRACE=1` for debugging only. Each `step` line contains
the absolute position, width, committed count, then the width + 1 input
IDs and the same number of target predictions. Traces can expose token
content. Omit the variable when measuring speed.

## Greedy decoding and HTTP

With an active R9700 lease, set BF16 to the boundary directory and ASSISTANT
to the INT4 assistant directory. Both target and assistant use the same
embedding and head. Omit `--drafter` and `--draft-width` for plain decoding.
Use `--model` for the configuration and tokenizer in either mode.

```sh
gpu-run r9700 -- build/pclq-hip/uka --model "$BASE" --pclq-cache "$CACHE" \
  --pclq-bf16 "$BF16" --drafter "$ASSISTANT" --draft-width 3 \
  --serve 127.0.0.1:18080 --max-seq 2048
```

Send a POST to `/v1/chat/completions` with model `muse-glimmer-1.5-30b-pclq`
and temperature zero for greedy verification. Sampling uses plain decoding.
For CLI generation replace `--serve 127.0.0.1:18080` with
`--chat --prompt-text 'Describe a rainbow.' --max-new 128 --print-text`.

To check 256 fixed greedy IDs per EN, JP and CODE prompt, use a new output
directory and wait for the detached job. The harness checks prompt IDs and
generation lengths, records total card usage every 10 ms, and stops on the
first mismatch. Each decode rate excludes prefill and includes first-use
costs. The speculative summary line also gives throughput including prefill.
Pass `--reference PREVIOUS_RESULTS` to also compare every prompt and generated ID
with the corresponding plain log from an earlier run. For comparisons spanning
midnight, add `--replay-prompts` to reuse those rendered prompts verbatim.
Otherwise the chat template inserts the current date on each invocation.
For GPU-controlled runs, add `--gpu-spec --backend aql`, `--gpu-spec --backend native`
or `--gpu-spec --backend hip` to the parity command. It defaults to auto in
that mode and requires the requested handoff and queue counts. For ordinary
host selection the parity harness defaults to width 3. Pass `--draft-width` with 1, 3, 7 or 15
to check a specific width, or `auto` to check online width selection.
The script checks the number of proposals and reports
rounds, drafted and accepted counts. These include the full final block,
even when only its first few tokens fit within the 256-token limit.

```sh
gpu-run r9700 --detach -- python3 -Bu scripts/glimmer_pclq_parity.py \
  --binary build/pclq-hip/uka --model "$BASE" --cache "$CACHE" \
  --bf16 "$BF16" --drafter "$ASSISTANT" --out "$RESULTS"
```

## Measurement

Run `scripts/glimmer_pclq_bench.py` inside gpu-run with the arguments
`--binary RUNNER --base BASE --cache CACHE --out NEW_DIRECTORY verify`.
Repeat with a fresh directory and the mode `sweep` after reviewing generation.
For a BF16 sweep add `--bf16 "$BF16"`. Resume and summary checks reject
mixing boundary directories. Older result directories without metadata are
treated as INT4. BF16 summaries have the suffix `-bf16`. The dense INT8
control in `verify` with BF16 boundaries exceeds the R9700 memory reserve.
Use the greedy parity command above for that combination.
Use `--card 2` for the integrated GPU on a host where card2 is its sysfs entry.
Use detached jobs and explicit timeouts for long sweeps. The measurement
script uses the benchmark-only `--pclq-fixed` switch to collect 256 greedy IDs
even after EOS. Interpret generated answers only up to the first EOS.
The first decode invocation includes graph capture and is excluded from
replay throughput. TTFT starts with the first prefill chunk and ends after
the first greedy selection, excluding loading and tokenization. VRAM is total
device usage sampled every 20 ms. The maximum prompt reserves 257 positions
for decode and the runner's safety slot. No prefix cache or profiler is used.
Delete temporary verification caches when finished. The dense .i8 files are
needed only by the verification control.

The sweep alternates ascending and descending passes. On card 1 it takes four
samples per length from 2K through 64K, three at 128K, two at 256K and one
each at 512K and the maximum prompt. On card 2 it takes two per length from
2K through 16K. Use `--previous DIR` to continue after a completed prefix
with identical settings. New rows go into a fresh directory. To check the
full schedule and regenerate both CSV files, run
`python3 -B scripts/glimmer_pclq_summary.py --card 1 --out RESULTS FIRST [REST]`.
Each row is checked against the runner's log and generated ID digest. Report
medians, the arithmetic midpoint for two samples, and the highest sampled
device usage. A single observation gives no information on timing variance.

For card 2, dedicated VRAM alone misses most UMA allocations. The CSV also
lists the maximum of the four HIP memory readings (after model load, cache
allocation, prefill and decode) and a separate 20 ms GTT counter when present.
These counters have different scopes and must not be added together.

[Recorded measurements, parity and job IDs](measurements/glimmer-pclq/README.md)

## 2.00 bpw RLE12+G4 with Option A

Pass `--rle2` to `scripts/glimmer_pclq_pack.py` with the 2.00 bpw model
as `--model` and a fresh build subdirectory as `--out`. Use the usual
KRT kit including its 4.00 bpw table, g++, CPU PyTorch and NumPy.
The producer builds a private copy under the output directory. Its two
G2 writer calls use the G2 stream specification and the corresponding
canonical codes. Archive decoding uses the original 2.00 bpw table.
This intermediate recoding preserves the packet-derived weights.
The overlay supplies su, sv, tile RMS, all four layer norms and final norm.
The pinned CPU transcode source matches Altena-Works/kumiko-runtime
4069692. New --rle2 caches use Z2. Existing Hybrid caches still use Rank on gfx1201.

### Historical R9700 measurements with Hybrid and Rank

The 52-layer overlay model passed archive FP32 bit comparison for all
25,163,726,848 weights. The packer tested all 416 projections with one
seeded activation each (961031 + projection index), checking GPU weights,
INT32 partial sums and FP32 results against the kit scalar path. The
prefill audit also passed all 416. Runtime projection storage was
14,518,919,168 bytes (4.615825 bpw, excluding boundaries and workspace).

Plain greedy HIP graph, batch one, first 2048 IDs of full.ids, chunk 256,
256 generated tokens, median of three unprofiled runs. Decode counts
255 replays after the first token. Peak is sampled device usage at 10 ms
intervals during those runs. Each boundary repeated all 256 IDs exactly.

| Boundary | Prefill tok/s | Decode tok/s | Peak GiB |
|---|---:|---:|---:|
| BF16 | 1117.89 | 30.89 | 19.08 |
| INT4 | 1129.25 | 33.10 | 15.98 |

Teacher forcing on full.ids (SHA-256
`cbb10a210e649b0b76a5b1708d99893fa7bb94c7b54fad36a7b9475cb53d68ad`),
16 WikiText-2 and 6 Python blocks, reset KV each block, 512 scored
targets per 513 IDs, two forwards of 256 each. One run, no truncation.
Descriptive PPL on these blocks only. Historical controls from results3.txt.

| BF16 boundary | WikiText-2 | Python |
|---|---:|---:|
| INT4 (historical) | 10.6133 | 2.0160 |
| PCLQ 4.00 (historical) | 10.2392 | 1.8532 |
| PCLQ 2.00 Option A | 11.5705 | 2.4868 |

For the same 2048-ID input, greedy parity was 256/256 with dense INT8
under INT4 boundaries. The BF16 + dense control was rejected by the
existing VRAM check (32 GiB plus KV). With BF16 boundaries a private
control build disabled Rank conversion and Batch allocation in load_pclq
to use the original per-row Hybrid path. All 256 IDs matched production.
English, Japanese and Python prompts each repeated 256/256 with BF16
boundaries (two fixed-length runs per prompt, including past EOS).
These controls test the execution format, not equivalence between rates.

### Original Z2 on R9700 (b8bc915)

Build the packer, audit and runner together. Use the same --rle2 invocation
above with a new output directory (55 GB free for packing). The UKA-Z2-1
cache contains .z2 projections for inference and .hy7 and .i8 files for
validation. The latter two are disk controls. Ordinary inference uploads
only .z2 projection data. The previous UKA-HY7-1 cache remains readable.

Each Wave32 lane reads a 16-byte record for 64 signed symbols. The decoder
sign-extends each low pair, then XORs the upper pair at positions listed
in the exception stream. Each exception contains a six-bit position and
two correction bits. One 32-bit base and 16 byte endpoints index 1024
weights. The packer rejects more than 255 exceptions in such a group or
a nonempty Hybrid overflow stream. A tile uses 256 threads to reconstruct
its polar plane. The HIP kernel combines symbols and plane in registers
and computes INT32 dot products before the existing ordered FP32 reduction.
Prefill reuses the single-projection INT8 workspace. Grouped Rank kernels
and paired Rank prefill are bypassed for Z2.

| Resident projection component | Bytes |
|---|---:|
| Low pairs | 6,290,931,712 |
| Exceptions | 1,043,527,653 |
| Directory | 491,479,040 |
| Polar tables and streams | 424,574,592 |
| Side arrays including scales | 19,711,744 |
| Descriptors | 53,248 |
| Alignment padding | 59,035 |
| Total | 8,270,337,024 |

The audit reported the same byte count, 2.629288 bpw over 25,163,726,848
weights. Peak device usage below includes boundaries, KV and scratch.
The archive and pack checks passed all 416 projections with Option A,
including traced signed weights, INT32 sums and FP32 outputs. A corrupted
exception count was rejected. The separate audit compared Hybrid against
Z2 on all projections for 17/65 prefill and 2/4/8 verification rows.
Both Hybrid and dense file digests matched the previous 832 digests.

Same-lease, profiler-free A=Rank, B=Z2, ABBAAB per boundary. Same 2048
input IDs and timing convention as above. Three trials per cell, median
rates and maximum sampled VRAM. See [individual trials](measurements/glimmer-pclq/gfx1201-z2.csv).
These are descriptive results for this checkpoint and context only.

| Boundary | Codec | bpw | Prefill tok/s | Decode tok/s | Peak GiB |
|---|---|---:|---:|---:|---:|
| BF16 | Rank | 4.615825 | 1124.74 | 30.93 | 19.08 |
| BF16 | Z2 | 2.629288 | 790.75 | 24.79 | 13.26 |
| INT4 | Rank | 4.615825 | 1125.46 | 33.14 | 15.98 |
| INT4 | Z2 | 2.629288 | 801.57 | 26.30 | 10.16 |

All 12 runs reproduced the previous 256 greedy IDs for the corresponding
boundary. Two additional Z2 runs per BF16 chat prompt (English, Japanese,
Python) each reproduced 256/256 previous IDs, fixed length past EOS.
Z2 saves about 5.82 GiB of peak VRAM at a cost of about 20% decode
throughput and 29% prefill throughput. Prefer the existing Rank cache
when throughput is the priority. No new PPL run was performed.

### Wave32 Z2 on R9700

The same UKA-Z2-1 cache can be loaded directly. On gfx1201 the loader
factors the polar transform by wave and stores the live planes contiguously.
The high bit of each exception endpoint selects the complement of a shared
plane. Upload permutes the six position bits to match the packed two-bit
fields. The disk cache remains 2.629288 bpw. All 416 device projections
together occupy 9,320,652,288 bytes (2.9632025 bpw), including alignment,
guard words, descriptors, scales and indexes. Small K/V projections can
individually exceed 3 bpw. The loader checks the aggregate limit. Projections
requiring residuals or more than seven bits per endpoint retain the old path.

The decode kernel reads up to eight events using three aligned DWORDs and
handles excess events in a loop. It replicates 16 sign bits in parallel,
uses signed dot4 on values scaled by four and divides the exact integer
sum by four before the ordered FP32 reduction. Q/K/V/gate and MLP gate/up
share rotation launches. The output and down projections fuse their gates.
Prefill expands directly into the paired K16 layout for the existing WMMA
kernel on eligible shapes. The old throwaway GEMV is absent on this path.

#### Checks and measurements

A is the b8bc915 runner. B is Wave32 Z2. The 2.00 bpw Option A cache was
rebuilt from all 52 layers. Its 1,248 SHA-256 entries matched the original
manifest. Dense controls were discarded after verification to save disk.
The packer compared the 25,163,726,848 weights against the CPU archive
and checked the original GPU paths. The independent device audit exercised
all 416 Wave32 projections against Hybrid, including canonical signed
weights, INT32 partials, FP32 output, grouped and gated calls, 17/65-row
prefill and 2/4/8-row verification. That revision tested 16-row WMMA only for Rank. The unified
runner also tests 16-row WMMA for Wave32 Z2. Two runs for each BF16 EN/JP/CODE prompt matched the
original 256 IDs. All 12 timed runs matched the corresponding 256 IDs.

Same lease, ABBAAB per boundary, first 2,048 IDs from the same full.ids
file, chunk 256, fixed 256 greedy tokens. Median of three rates, 255
unprofiled HIP graph replays after the first token. Peak is the maximum
10 ms sampled device usage over three runs. The figures describe this
checkpoint, device and workload. See [trials](measurements/glimmer-pclq/gfx1201-z2-wave.csv)
and the separate [INT8 control](measurements/glimmer-pclq/gfx1201-2p0b-dense-int4.txt).

| Boundary | Variant | bpw | Peak GiB | Decode tok/s | Prefill tok/s |
|---|---|---:|---:|---:|---:|
| BF16 | A | 2.6293 | 13.26 | 24.93 | 797.02 |
| BF16 | B | 2.9632 | 14.17 | 39.91 | 1161.29 |
| INT4 | A | 2.6293 | 10.16 | 26.24 | 802.06 |
| INT4 | B | 2.9632 | 11.07 | 43.62 | 1173.00 |

The measured increase in peak usage is about 0.92 GiB. BF16 decode falls
slightly short of 40 tok/s. Both prefill medians exceed the previously
measured Rank rates. The INT8 control uses scalar per-row prefill. Its
measurement-only loader reconstructed and verified the original dense
blobs in memory before running the unchanged dense kernels.

#### Diagnostic scope

The gfx1201 ISA for A's single-row dot shows four (B64) or five (B128)
barrier signals and 41 VGPRs. The B grouped decode shows one barrier,
57/53 VGPRs and compiler occupancy estimates 16/13 respectively. The
standalone B fused kernels use 58–59 VGPRs and one barrier. Paired
expansion uses 46–48 VGPRs and no barriers. Scratch was zero in these
kernels. Contiguous LDS lane indexing avoids strided access for the
integer reduction. Bank conflicts and achieved occupancy were not
measured with hardware counters.

In a development build before the final plane reordering, HIP graph
diagnostics used eight layers, constant activation bytes, one warm-up,
five timed batches of 50 graph replays, median microseconds per projection.
The following standalone fused calls isolated work by deliberately
omitting parts of the decoder. Only the full column computes valid
outputs. Differences overlap and cannot be added or applied to E2E.

| Projection | Full | Omit polar | Omit events | Omit both |
|---|---:|---:|---:|---:|
| MLP gate B64 | 92.37 | 75.64 | 78.47 | 59.25 |
| MLP down B128 | 94.71 | 78.11 | 81.13 | 59.77 |

Thread-count changes and non-temporal body reads did not improve the
2K pilot consistently. An unaligned 8-byte load pilot was within 1% of
the aligned implementation, so it was not selected.


## Unified R9700 measurements

The [unified report](measurements/glimmer-pclq/unified/README.md) includes
the five configurations, parity checks, VRAM samples, quality intervals
and the ZP4 and FITQ2 results.

All five configurations use the same INT4 model directory for configuration
and tokenization. Omit the cache for the INT4 decoder. Pass the Hybrid or
Z2 cache for PCLQ. With either decoder, `--pclq-bf16` selects the embedding,
final norm and head from the BF16 boundary checkpoint. Without this flag
PCLQ retains the final norm from its cache, including the Z2 polish overlay.

For the fixed-length CLI, `--pclq-fixed` disables EOS stopping and also
works with the INT4 decoder. Set `UKA_GLIMMER_REQUIRE_IB=1` for native
benchmarking to reject individual dispatch fallback. HIP, Native and AQL
executables must come from the same build. The following command assumes
an active R9700 lease and a fresh output directory.

```sh
gpu-run r9700 -- python3 -B scripts/glimmer_pclq_matrix.py \
  --bin-dir "$BUILD" --model "$BASE" --drafter "$ASSISTANT" \
  --p4 "$HYBRID" --z2 "$Z2" --bf16 "$BF16" --full "$IDS" --out "$OUT" \
  ZB EN exact plain native 3 7 15 auto gpu aql
```

The first letter of II, IB, PB, ZB and ZI selects INT4, Hybrid or Z2.
The second selects INT4 or BF16 boundaries. Each trial uses a fresh
process, a 4096-token cache, chunk 256 and 256 greedy outputs. The panel
reuses the rendered prompt IDs from the previous BF16 comparison.
`gpu` and `aql` both request device-managed adaptive widths.
For KFD DFlash, append `native-3 native-7 native-15 native-auto native-gpu`
to the mode list. The last two select host and GPU width decisions,
respectively. Each captured graph must bind a single fixed IB. Adaptive
GPU decoding can bind one graph per visited width, including width zero.
The combined draft, verify and commit graph can have over 1,365 nodes.
HCQ now accepts up to 2,048 nodes, allocating each IB at its actual size
and retaining the separate 1 MiB kernel argument limit.

To isolate assistant history, build the optional HIP diagnostic and pass
one or more short HIP Plain logs from the same configuration. The logs
must contain the rendered prompt and all 256 generated IDs. Use `-` for
an absent cache or boundary directory. Keep the R9700 leased.

```sh
cmake --build "$BUILD" --target uka-glimmer-history-check
gpu-run r9700 -- env UKA_GLIMMER_GRAPH=1 "$BUILD/uka-glimmer-history-check" \
  "$BASE" "$ASSISTANT" "$Z2" "$BF16" "$IDS" "$OUT/ZB/EN/exact-0-plain.log"
```

The diagnostic compares width 3 twice with fresh caches. One arm passes
the real target residuals to the assistant. The other passes the same
number of rows at the same positions from the first 512 tokens of the
ninth line of full.ids, computed with a separate KV cache. Only the
assistant input changes. Both arms must reproduce the Plain IDs. Each
output line gives the zero-based case index, history source, rounds,
proposals, accepts, total appended rows, changed rows and matching IDs.
These are acceptance checks and are excluded from latency measurements.

For quality, run the same HIP executable once per condition. Each line
contains 513 IDs. Feed its first 512 tokens in two chunks, reset KV between
lines, and compare predictions to the next token. Example for the IB reference:

```sh
gpu-run r9700 -- "$BUILD/uka-glimmer-run" --model "$BASE" --pclq-bf16 "$BF16" \
  --max-seq 513 --chunk 256 --prompt-batch "$IDS" --eval-logits "$OUT/IB.f32"
python3 scripts/glimmer_pclq_quality.py "$IDS" "$OUT" IB
```

Keep IB.f32 for scoring the remaining conditions. Each FP32 dump requires
about 8.48 GiB. The scorer verifies the corpus digest, exact file lengths
and finite logits. It computes KL(IB || model) in nats over all 202048
tokens and uses 10000 paired bootstrap draws of whole blocks, stratified
by corpus. This is a comparison to an INT4 decoder with BF16 boundaries.
It cannot estimate divergence from an unquantized decoder.

### Zero-Polar storage on gfx1201

Set `UKA_GLIMMER_ZP4=1` with a verified Z2 cache to transcode at upload.
The [v5.0.0 ZP4 definition](https://github.com/Altena-Works/kumiko-runtime/blob/v5.0.0/docs/architecture_v5.md)
uses 4 bits per weight before its header and outliers. This implementation
uses the same clipped odd lattice, with a UKA-specific Wave32 arrangement.
The resident array contains two 16-byte vectors for each 64-weight group.
A directory of masks and prefix counts selects a fixed correction vector.
Unexceptional groups share the zero vector. The XOR restores each signed
byte before the dot product, so INT32 block sums include the tail. Deferring
the correction to a floating-point epilogue would change these sums.
The original Polar array is released after conversion. No Polar transform,
Huffman table or variable-length escape loop runs during projection.

The [v5 FITQ2 packing interface](https://github.com/Altena-Works/kumiko-runtime/blob/v5.0.0/krt/pclq_rt_format.py)
takes existing two-bit codes and two affine parameters per 128×128 tile.
Its 4112-byte payload is exact for that input domain. Before discarding the
dense verification files, run the CPU check below to count tiles that
cannot preserve the original integer numerators in this format.

```sh
rtk bypass c++ -std=c++20 -O3 tools/glimmer_fitq2_audit.cpp -o "$BUILD/fitq2-audit"
rtk bypass "$BUILD/fitq2-audit" "$Z2"
```

A tile with five distinct signed values cannot be represented by four codes
under one affine mapping. Passing this necessary test alone would not prove
FP32 parity. The audit reads the trusted Shape8 dense controls from the same
pack. It does not convert weights or modify the cache.
