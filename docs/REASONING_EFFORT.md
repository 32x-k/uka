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

## Tool controls and history

Chat endpoints accept `tool_choice` values `auto`, `none`, `required` or
`{"type":"function","function":{"name":"lookup"}}`. A named choice exposes
only that function. Set `parallel_tool_calls` to false to return at most
one accepted call. These controls apply to the new turn. The server rejects
unknown selections, missing required declarations, explicit parallel calls
with `none`, and malformed historical arguments with HTTP 400 before SSE.
Argument validation checks JSON and object shape, not arbitrary JSON Schema
constraints. Required calls use a prompt instruction and an output check.
If the model produces no matching call, the server reports a generation
error (HTTP 500 or an SSE error after streaming starts).

Nano keeps IDs in the API history only. V15 encodes each call as
`[TOOL_CALLS]name[ARGS]{...}` and each result as
`[TOOL_RESULTS]text[/TOOL_RESULTS]`. Qwen4 reorders consecutive results
when all IDs resolve to the preceding call list. Unresolved runs keep their
input order. Each result is a separate tool turn.

Glimmer returns `reasoning_content`, `commentary`, `content` and `tool_calls`.
Retain the assistant message's ordered `events` array for replay. Each event
has a `recipient`, an `end_turn` flag and either `content` or a zero-based
`tool_call_index` into that message's calls. SSE deltas carry `event_index`
and `recipient`. Concatenate text within each index and keep the original
order. Only EOT or EOS closes the turn. EOM separates messages.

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
The generator reads tokenizer data only and writes 100 cases covering exact
template bytes and IDs. Run from the repository root.

```sh
PYTHONPATH="$QWEN4" python scripts/reasoning_oracle.py \
    "$NANO" "$FLASH" "$MUSE" "$QWEN4" > build-cpu/oracle.jsonl &&
rtk bypass build-cpu/uka-reasoning-test "$QWEN4_GGUF" \
    "$MUSE/tokenizer.json" "$NANO/tekken.json" < build-cpu/oracle.jsonl
```
