# Shared text sampling

Qwen, Nano and Glimmer start in greedy mode. To use a publisher's recommended
values, explicitly pass `--sampling-config /path/to/generation_config.json`
from the selected model. This reads the sampling fields below, without
guessing a preset from the model name. Missing fields keep their current
values. In this file `do_sample: false` sets temperature to zero and
`do_sample: true` without a temperature sets it to one. Other generation
settings such as stop tokens or beam search are outside this loader.
CLI options apply in order. HTTP requests override server defaults.

| CLI option | JSON key | Default | Range |
| --- | --- | ---: | --- |
| `--temperature` or `--temp` | `temperature` | 0 | ≥ 0 |
| `--top-p` | `top_p` | 0.95 | (0, 1] |
| `--top-k` | `top_k` | 40 | integer ≥ 0, zero uses all tokens |
| `--min-p` | `min_p` | 0 | [0, 1] |
| `--presence-penalty` | `presence_penalty` | 0 | [−2, 2] |
| `--frequency-penalty` | `frequency_penalty` | 0 | [−2, 2] |
| `--repetition-penalty` | `repetition_penalty` | 1 | > 0 |
| `--seed` | `seed` | 0 | unsigned 64-bit CLI, JSON integers below 2^53 |

The aliases `--repeat-penalty` and `repeat_penalty` remain available.
All numbers must be finite. Zero seed requests entropy. Use a nonzero seed
to replay a request with the same backend, prompt and settings.

## Distribution

1. Count occurrences in the last 128 prompt and generated tokens. For a
   previously seen ID divide positive logits by repetition penalty or
   multiply nonpositive ones, once. Subtract presence penalty and
   count times frequency penalty. Legacy greedy with repetition above one
   and no additive penalties keeps its per-occurrence FP32 operation.
2. Rank by decreasing score, breaking ties by increasing ID. At temperature
   zero return the best ID. Otherwise retain up to top_k, or all if zero.
3. Weight by exp((score − peak) / temperature). Drop weights below min_p
   times the largest weight. Retain the shortest prefix reaching top_p of
   the remaining mass, including the crossing token. Draw from that prefix.
   The common sampler ignores NaN and negative infinity. Positive infinities
   share the mass. An empty support is an error.
4. Probabilistic requests bypass speculative verification, including MTP
   and DFlash2. Unmodified greedy requests keep their original fast paths.

Qwen uses HIP merge passes and a double-precision prefix sum. Active host
masks and unavailable scratch use the CPU implementation. Nano and Glimmer
sample host logits. The CPU reference uses a partial sort and sequential
sums. Floating-point reductions may differ at probability boundaries.
The CPU test checks analytic distributions. The separate GPU sample test
compares token IDs on fixed draws and requires a GPU.

## Structured chat output

Qwen, Nano and Glimmer accept the following Chat Completions request field.

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "answer",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "status": {"type": "string", "enum": ["ok", "unknown"]},
          "values": {"type": "array", "items": {"type": "number"}}
        },
        "required": ["status", "values"],
        "additionalProperties": false
      }
    }
  }
}
```

Omit the field or use `{"type":"text"}` for ordinary sampling. Use
`{"type":"json_object"}` for an arbitrary JSON object. Describe the desired
content in the prompt. The grammar controls syntax and schema membership
independently of prompt rendering.

The supported [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
subset requires an object root and an explicit type at each node. Arrays
need an items schema. Scalar types are string, number, integer, boolean and
null, with optional nonempty, type-matched enum lists. The name contains
1–64 ASCII letters, digits, underscores or hyphens. Schema depth is limited
to ten nodes, each enum to 1000 values, and numeric enums to finite doubles
of magnitude below 2^53. Schema titles and descriptions are annotations.
Closed objects and enums use canonical JSON spellings for keys and values.

With strict enabled every object must declare its properties, require all
of them and set additionalProperties to false. Keys follow declaration
order. With strict omitted or false, the supplied constraints still apply,
but optional keys, arbitrary key order and open objects are allowed.
Unsupported keywords, invalid formats and combinations with nonempty
tools or non-null stop return HTTP 400 before streaming begins.

A request-local parser tests each candidate's decoded bytes before ranking,
including transitions inside a token. EOS is eligible only after a complete
object. The host sampler handles these requests one token at a time, without
MTP, DFlash2 or greedy batching. Output bypasses reasoning and tool markup
parsing and Qwen translation. JSON nesting is limited to 128 containers.
A length-limited response may contain an incomplete prefix. Check the
finish reason before consuming the result.
