# DoSA and DoSA++ index selection

Multi-row prefill defaults to DoSA++ when the group ends beyond 2048
keys. Short groups, single rows, decode, verification and draft keep
their original paths. Set `UKA_NANO_DSA_MODE=legacy` to restore the
original scorer and ordered radix top-k without optional KV optimizations.

Explicit GVR and streaming selections retain their own paths.
`UKA_NANO_DSA_MODE=dosa` requests interval screening and
`UKA_NANO_DSA_MODE=dosa++` forces the tiled prefill policy.
Both override GVR/stream flags and leave FP8 gather independent.

## DoSA

A 3072-key prefix establishes a conservative floor for the top 2048.
Every later block loses cutoff ties to the prefix. Coordinate intervals
bound the dot product. Select the opposite endpoint for a negative mix,
including the key scale after ReLU. Nonnegative scales and monotone FP
operations preserve the bound for finite packed inputs and scores.
Two-key blocks tighten the intervals because different keys can supply
each coordinate's minimum. Dense inputs may skip nothing.

## DoSA++

A shortlist from one query can miss even the best keys of the next
query. Share the decoded keys across up to 16 queries and score every
causal key independently for each query. Keep all four ReLUs, signed
mix weights, the original scale order and the existing ordered radix.
The only workspace is 2048 bytes per query for unpacked E4M3 heads.

Each group of eight lanes scores one key. Lane i computes the original
wave's partial sums for lanes i, i+8, i+16 and i+24. Each partial sum
visits four coordinates in steps of 32. With contraction disabled,
`fold` performs the first two stages of `sum32` in registers, then
shuffles at offsets 4, 2 and 1 reproduce the remaining stages.

## Verification

The CPU test (seed 18437) checks lengths 4096, 32768 and 131072 with
uniform, normal, spike, tie and negative fixtures plus independent dense
queries with per-key power-of-two scales. Each pair tests L-1 and L.
The dense 4103 case also exercises a partial block. Require bitwise
score parity, unique causal positions and full top-2048 overlap.

`uka-nano-bench --dsa-dosa` compares all three selectors on identical
packed inputs (seed 1379). It checks DoSA++ scores and ordered IDs
against full scoring and a second graph replay. Timing uses 16 rows.
A separate 256-row case checks repeatability with a partial key tile.
These synthetic checks do not measure model output quality.
