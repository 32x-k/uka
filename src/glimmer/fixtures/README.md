# Muse Glimmer 1.5 30B packed INT4 fixtures

These two files are the CPU-only oracle and its output for the canonical
`fractional_q4` (gs256 weights, gs32 global KV) and W4A8 layout. They contain no
model weights, no tensor payload, and no machine-local paths.

- `fractional_q4_reference.py` — dependency-free scalar oracle (Python standard
  library only). Emits `synthetic_vectors.json` next to itself.
- `synthetic_vectors.json` — 12 group-level cases (`group_size` 32 and 256:
  zero, constant positive/negative, signed ramp, positive-only, negative-only)
  with FP16-rounded scale/offset, canonical packed bytes, RTNE codes, BF16
  dequantization bits, A8 activation codes, integer dot, activation sum and the
  FP64 grid dot.

Provenance: both files are byte-identical copies of the Muse Glimmer INT4
implementation handoff `tests/` directory (2026-12-20 JST). `uka-glimmer-fractional-q4-test`
loads the JSON at run time; regenerate with

```
python3 src/glimmer/fixtures/fractional_q4_reference.py
```

The oracle deliberately does not claim bit-exact model arithmetic: the dot
identity uses the pre-BF16 dequantization grid, and the A8 inputs are drawn from
the oracle's own RNG stream (they are not serialised, so the C++ test checks the
A8 quantiser against an independent transcription of the spec formula instead).
