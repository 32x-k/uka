# Nano generation

The standalone Nano generator uses a native Nano v15 checkpoint (params.json,
tekken.json, the consolidated index and all four shards). Build with HIP for
both gfx1201 and gfx1151 and install PCRE2 development files for the UTF-8
tokenizer. Set UKA_NANO_MODEL_DIR to the checkpoint directory before configuring
to register the optional real vocabulary and header test.

```sh
cmake -S . -B build -DCMAKE_CXX_COMPILER=hipcc -DUKA_HIP_ARCHS='gfx1201;gfx1151'
cmake --build build -j4 --target uka-nano uka-nano-device-test uka-nano-tekken-test
./build/uka-nano-tekken-test "$UKA_NANO_MODEL_DIR"
```

With both GPUs leased, run the device test and then generation. Follow the
workspace lease and job rules, including release after use. For longer runs use
detached jobs and wait for each job to finish before starting another.

```sh
gpu-run all -- env UKA_PROF=0 ./build/uka-nano-device-test
gpu-run all -- env UKA_PROF=0 ./build/uka-nano-generate "$UKA_NANO_MODEL_DIR" 256 "Hello"
```

Arguments are the directory, output token limit, and one or more separate
single-turn prompts. The prompt template is BOS, INST, ordinary text, /INST.
The diagnostic output includes control tokens and token IDs. Use a larger
limit for models that spend many tokens reasoning. The default capacity is 2048 processed positions including the prompt.
Use `--max-seq N` for Plain up to 1048576. Pass `-` as a prompt to read
standard input. Requests exceeding capacity are rejected without truncation.
Above 2048 capacity the eight attention layers store E4M3 K, V and index
keys with one scale per 128 elements. Each query beyond position 2048
uses four indexer heads to select exactly 2048 causal positions. Ties
prefer earlier positions. The selected K/V rows are expanded in token
order for the same 16-head reduction as short prompts.

Append `--repeat-check` to reset the recurrent state and cache position and
run each prompt twice. This mode always compares the full requested number
of greedy IDs, continuing past EOS for the comparison only. The displayed
text stops at the first EOS. Decode timing excludes the first token and
includes any post-EOS steps in this mode. Memory samples are device-wide.

Plain M=1 is the default. Append `--mtp` before `--repeat-check` to load the
depth-three draft layer, or use `--no-mtp` for Plain. The MTP path keeps
a separate causal cache, verifies the current token and three proposals
together, and commits GDP state and convolution history at the accepted
prefix. The remaining one to three output slots use Plain. The acceptance
fraction is `accepted / proposed` and excludes the target bonus token.
Only consecutive matches count. For MTP, `accepted_by_depth=a,b,c` counts
matches at each successive position. The conditional rates are
`a / (proposed / 3)`, `b / a` and `c / b` when their denominators are
nonzero. Their numerators sum to `accepted`. The draft receives the normalized
final wide readout and the next token embedding. Each subsequent draft step
uses the normalized output of the preceding draft layer. Both inputs
have their own additional Megatron RMSNorm before projection.
At the default capacity both modes bind routed expert
IDs 0 through 232 to gfx1201 and the remaining IDs to gfx1151. Larger
capacities automatically reduce this split to reserve cache space.
MTP has a separate dense draft cache and is limited to 2048. The loader
checks names, shapes, types, byte ranges and shard membership before device
allocation. Use trusted checkpoint files.

Plain prompt processing uses chunks of 16 positions, then groups of four
and a scalar remainder. Only the last prompt position needs the output
head. Append `--serial-prefill` for the single-position reference path.
MTP always uses serial prompt processing to populate its draft cache.
`ttft_s` measures prompt processing through the first greedy ID, excluding
model loading, tokenization and state reset. `--fixed-count` continues
after EOS like `--repeat-check` but runs each input once.

### Plain prefill kernels

The first 36 layers keep the original projection and GDP preparation
order to limit rounding differences before top-k routing. In the second
half, full 16-position blocks use gfx1201 BF16 WMMA for aligned MXFP8
trunk and BF16 latent projections. Latent inputs contribute two additional
residual products. Eight waves reduce K in a fixed order with FP32
accumulation. The router, BF16 GDP projections, indexer key and
four-position tails use the existing projection kernels.

Prompts shorter than 16 positions retain the original GDP preparation.
All GDP layers keep each state column in registers across the block.
In the second half, the GPU also computes the causal convolution and
copies the final three pre-convolution rows back before scalar processing.
On both GPUs, expert batches use tiles of 16, 8, 4, 2 or 1 positions,
preserving the per-token reduction order.

Plain and MTP decode reuse the pinned projection buffers for GDP
transfers and look up expert pointers in a table built at load time.
Four-position verification uses separate upload slots and one causal
attention batch. GDP state and convolution history remain available at
each prefix. Serial Plain runs keep their original transfer path.

Batched prefill is approximate. Use `--serial-prefill` for the scalar reference
and `--repeat-check` for greedy repeatability. MTP uses the scalar prompt
path. The device test covers projection layout, causal convolution, GDP
state and expert tiles without loading the checkpoint.

## Image input with EXL3-INT8

Both the HIP and Native generators accept repeated `--image FILE` options.
Images appear in argument order immediately after the opening instruction
token of each prompt. `--vision-model DIR` points to the original Nano
checkpoint containing params.json, the consolidated index and the original
vision shard. If omitted, the loader looks in the language model directory
and then in its sibling with the `-EXL3-INT8` suffix removed.

Build the server aliases and generators with
`cmake --build build --target uka-nano-serve uka-nano-serve-native`.
With both GPUs leased, for example:

```sh
gpu-run all -- ./build/uka-nano-generate "$EXL3_DIR" 128 "Describe this image" --image photo.jpg --vision-model "$ORIGINAL_DIR"
gpu-run all --detach -- ./build/uka-nano-serve-native "$EXL3_DIR" --vision-model "$ORIGINAL_DIR" --port 18080
```

The server aliases take the same options as the corresponding generator
with `--serve`. User content arrays preserve the order of text and inline
image parts. For example, this request contains one red PPM pixel:

```json
{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/ppm;base64,UDYKMSAxCjI1NQr/AAA="}},{"type":"text","text":"What color is this?"}]}],"max_tokens":128}
```

Video and remote URLs return HTTP 400 before streaming starts. P6 PPM works
directly. PNG and JPEG use libpng and TurboJPEG when found at configure time.
Other builds and WebP require ffmpeg. The server limits decoded RGB data
to 256 MiB per request. Image patches, row breaks and end markers count
towards the context limit. Smaller images reduce CPU encoding time.

The CPU loads only the vision tensors once per image-bearing prompt and
releases the FP32 tower after encoding. Allow about 7 GiB of extra host RAM
for small images and more for large grids. Text requests skip the tower.
Image requests bypass token-only prefix reuse. The existing generation
timers exclude image preparation.

To test the loader and prompt construction on CPU, build
`uka-nano-vision-test` and run
`./build/uka-nano-vision-test "$EXL3_DIR" "$ORIGINAL_DIR"` with the usual
sibling layout. Without arguments it runs the model-free checks.

## Local chat server

Build the `uka-nano` target above. With both GPUs leased, run the server
as a detached job. Send requests from the same network namespace.

```sh
gpu-run all --detach -- env UKA_PROF=0 ./build/uka-nano --serve "$UKA_NANO_MODEL_DIR" --port 18080 --max-seq 32768
```

The loopback-only server accepts one request at a time. POST JSON to
`http://127.0.0.1:18080/v1/chat/completions`, for example

```json
{"model":"mistral-5-nano","messages":[{"role":"user","content":"こんにちは"}],"stream":true,"max_tokens":512}
```

The endpoint accepts string messages, function tools and either max_tokens
or max_completion_tokens. EXL3-INT8 also accepts the image parts above.
SSE emits reasoning_content, content and structured tool_calls,
then a finish reason and [DONE]. Tool arguments are returned to the caller
for validation and execution. SIGINT stops the server between generation
steps or prefill chunks. Wait for the job to exit before releasing the lease.

For repeated or extended prompts from one trusted client, the EXL3-INT8
server accepts `--reuse-prefix`. It is off by default. Keep it off when
unrelated callers share the endpoint. Timing and the server log reveal
whether a prompt shares a prefix with the previous request.

For a continuation, the server compares the new token IDs with the previous
prompt and the answer tokens the model has already consumed. An exact
extension keeps the live KV, recurrent state and convolution history. The
last prediction has yet to enter the model, so the new request supplies
that token. With MTP, it also completes the last draft row. Reformatting
the conversation or dropping reasoning content can prevent a match.

The server can also restart from the last prompt block, from just before
the last user turn, or from the end of the prompt. For a long single
message it favors a checkpoint near the end for small edits. It keeps the
KV rows in place and saves the recurrent state and convolution history.
The three snapshots and final hidden row use about 90.6 MiB on the
primary GPU when space permits, with pinned host memory as a fallback.

A restart requires matching token IDs and the same draft mode. With
drafts, an interior checkpoint must also match the next token. At the
endpoint the server can rebuild the last draft row for a new continuation.
For an identical prompt it runs the output head on the saved hidden row
and applies the current request's sampler again. If no checkpoint or
continuation matches, the server starts a fresh prefill.

The log reports `reused_prompt_tokens`. Serial and approximate WMMA
prefill bypass reuse. Saving a checkpoint can add latency on unrelated
prompts.

For a self-contained loopback smoke test with automatic SIGINT shutdown,
run the following command under the same lease in place of the server.

```sh
gpu-run all -- env UKA_PROF=0 python3 -u src/nano/serve_smoke.py ./build/uka-nano "$UKA_NANO_MODEL_DIR"
```

## EXL3-INT8 prefill capacity

The HIP and native generators default to 256 rows. Configure a separate build
with `-DUKA_NANO_CHUNK=512` to enable 512. In that build,
`UKA_NANO_PREFILL_CHUNK=256` caps execution at 256 while keeping the larger
allocations. A 256 build cannot increase its capacity at runtime.

`UKA_NANO_SHARE_SCRATCH=1` shares two R9700 arena regions. GDP and MQA use
different layers. On the same ordered stream the grouped up pass finishes
reading the gather result before the down pass writes its compact result.
Scatter consumes it before the next layer. Cached descriptors retain stable
addresses and cannot launch by themselves. No HCP pass or peer copy uses
these four views. The residual and draft temporary retain their separate
serial reuse after the target hidden rows have been exported. HCP expert
buffers, the peer DMA destination and the shared FFN output stay independent.

| Skipped float storage per row | 256 rows | 512 rows |
| --- | ---: | ---: |
| Mixer and grouped views (4096 + 1536 + 7680) | 13 MiB | 26 MiB |
| Draft temporary (6144) | 6 MiB | 12 MiB |
| Total relative to sharing off | 19 MiB | 38 MiB |

These are request bytes. Arena reservations have a 128 MiB minimum per block.
The old sharing option saved 7.5 MiB at 256. Placement uses the original
256-row DSA allowance and only the original credit if explicitly reinvesting.
The 512 build bounds grouped submits at 640 expert rows even on tails.
EXL3 projections split at 64 rows, dense projections at 32 and long attention
selection at 16. HCP route mailboxes still handle only 1, 2 or 4 rows.
A 512 prefill uses the host router and one head prediction.

Run the CPU layout test with an optional checkpoint directory to replay
primary allocation order from the headers.

```sh
cmake --build build-cpu-512 -j4 --target uka-nano-prefill-layout-test
./build-cpu-512/uka-nano-prefill-layout-test "$UKA_NANO_MODEL_DIR"
```

For the 3.25 bpw EXL3-INT8 checkpoint (4,580,397,530 resident tensor bytes,
2,575,368 bytes per expert), MTP enabled, sharing on, default DSA and ID
placement, the replay includes full HCP dispatch buffers, default descriptor
policy, and simultaneous high-water allocations for split results and inputs.
It excludes runtime overhead, other processes, profiling and optional sidecars.

| Context capacity | Hot experts | 512 upper bound in bytes | Margin to 31 GiB |
| ---: | ---: | ---: | ---: |
| 2048 | 10312 | 32210761896 | 1025.42 MiB |
| 8192 | 10312 | 32482270376 | 766.49 MiB |
| 32768 | 10240 | 32532962472 | 718.15 MiB |
| 131072 | 9953 | 32467295400 | 780.77 MiB |

At 2048 the arena reserves 30592 MiB including weights, activations and
padding. Direct requests add 38,353,064 bytes plus 80 MiB of split results
and 10 MiB of inputs. Sharing reduces the activation request from 544,883,712
to 505,037,824 bytes without changing that rounded arena total. The runtime
memory guards remain authoritative. GPU parity and performance require
separate validation.

The CPU layout test checks successor indices and allocation sizes. To check
device contents, build the optional HIP target and run it under a dual GPU
lease with an EXL3-INT8 checkpoint. It compares live target KV, draft KV and
index keys, committed GDP and convolution banks, and carry bytes against
serial prefill after poisoning the draft allocation between requests.

```sh
cmake --build build --target uka-nano-exl3-cache-test
gpu-run all -- ./build/uka-nano-exl3-cache-test "$UKA_NANO_MODEL_DIR"
```
