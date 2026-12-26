# MIX1 KV prefetch

Set `UKA_KV_PREFETCH=1` with `--kv-offload-8060s` to stage committed FP16
KV on the primary GPU. The option has no effect with local KV. It requires
room for one layer, up to 131072 rows. For two heads of dimension 256,
the K and V buffers together take 256 MiB at that limit, including the
32 MiB already reserved for prefill.

Tree verification schedules the next layer on a separate HIP stream after
the previous attention finishes reading its buffers. The primary stream
waits for both copies before attention. The transfer covers every committed
row. Tentative rows come from the ancestor table. Only accepted nodes are
replayed into the original KV store. Longer prefixes read UMA directly.
Tree graph capture is disabled while prefetch is enabled because the
copy length and head stride depend on the current prefix.

Dense prefill through 16384 rows can overlap the committed prefix copy
with projection. The primary stream copies the newly appended rows.
Sparse prefill and larger windowed prefill retain their existing paths.

The shutdown counter `KV prefetched layers` counts staging submissions.
It does not measure physical SDMA utilization. Compare with the same
offload placement and input with the option unset. Short contexts can
slow down because the extra copies and event waits cost more than the
reads they replace.
