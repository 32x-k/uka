# Nano text generation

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
Vision weights are omitted. At the default capacity both modes bind routed expert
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

This is a text-only greedy endpoint. It accepts string messages, function
tools, and either max_tokens or max_completion_tokens. Sampling options
are ignored. SSE emits reasoning_content, content and structured tool_calls,
then a finish reason and [DONE]. Tool arguments are returned to the caller
for validation and execution. SIGINT stops the server between generation
steps or prefill chunks. Wait for the job to exit before releasing the lease.

For a self-contained loopback smoke test with automatic SIGINT shutdown,
run the following command under the same lease in place of the server.

```sh
gpu-run all -- env UKA_PROF=0 python3 -u src/nano/serve_smoke.py ./build/uka-nano "$UKA_NANO_MODEL_DIR"
```
