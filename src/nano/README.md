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
