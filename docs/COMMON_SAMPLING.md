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
