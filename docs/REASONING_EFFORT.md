# Chat reasoning controls

The chat endpoints accept `reasoning_effort`, `enable_thinking` and
`preserve_thinking` at the top level or under `chat_template_kwargs`.
An omitted field selects the model default. Conflicting values, explicit null,
wrong types and unsupported controls return HTTP 400 before SSE starts.
Inspect `GET /v1/models` under `data[].reasoning` for the active model.

| Model | Levels | Server default | Disabled | Preserve history switch |
| --- | --- | --- | --- | --- |
| Mistral 5 Nano | low, high, max | low | no | no |
| Qwen3.8 Flash Next | low, medium, xhigh | xhigh | yes | defaults on |
| Qwen4 35B A3B | off, low, high, xhigh | high | yes | defaults on |
| Muse Glimmer 1.5 | low, medium, high, xhigh | xhigh | no | no |

Both Qwen adapters accept `none`, `off` or `enable_thinking=false`. With
`preserve_thinking=false` the current tool loop retains its reasoning.
Qwen4 identifies protocol boundaries by token ID. Ordinary input segments
cannot inject those boundaries. The server selects Qwen4 for the 40-layer,
256-expert trunk and Flash for the existing 48-layer, 512-expert model.
The checkpoint identity includes the adapter version. Bump it when changing
the template or tokenizer semantics. Prefix matching still checks token IDs.

Nano sends a Tekken v15 settings block after any available tools and before
the first instruction. The tokenizer's own default is high. Glimmer maps the
four levels to 8, 32, 256 and 512. An existing system strength is retained
when no effort was requested. A conflicting request is rejected.
Generation limits remain independent.

Nano one-shot generation preserves the original instruction without a settings block when no effort is specified.
For one-shot chat use `--reasoning-effort LEVEL`. Qwen also accepts
`--enable-thinking true|false` and `--preserve-thinking true|false`.
For Glimmer, use `--chat --prompt-text TEXT` to render the default chat
template. Specifying an effort implies chat mode. Plain token prompts and
raw text without chat options keep their existing behavior.

## CPU checks

Run `ctest --test-dir build-cpu -L cpu-fast --output-on-failure -j4`.
The HTTP test uses a synthetic vocabulary and a CPU fixture. No model
files are required for this lane.

For the optional reference comparison, use trusted local model directories.
The Python environment needs mistral-common, Jinja2, tokenizers, tiktoken
and blobfile. The Qwen4 directory needs encoding_qwen4.py, tokenization_qwen4.py,
tokenizer_config.json and tiktoken.model from
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main).
The native test requires PCRE2 and uses the Qwen4 GGUF vocabulary for both
Qwen adapters. Flash reference IDs come from its own tokenizer.json.
The generator reads tokenizer data only and writes 91 cases covering exact
template bytes and IDs. Run from the repository root.

```sh
PYTHONPATH="$QWEN4" python scripts/reasoning_oracle.py \
    "$NANO" "$FLASH" "$MUSE" "$QWEN4" > build-cpu/oracle.jsonl &&
rtk bypass build-cpu/uka-reasoning-test "$QWEN4_GGUF" \
    "$MUSE/tokenizer.json" "$NANO/tekken.json" < build-cpu/oracle.jsonl
```
