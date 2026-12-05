# R9700 queue smoke diagnosis

On 2026-12-06 the initial R9700 failure was reproduced with GTT queue pointers: the CPU published four dwords and rang the doorbell, while RPTR and the fence remained zero. A separate AQL vendor-packet experiment advanced WPTR to one packet but also timed out. Those experiments used a non-executable GTT allocation for the queue-control page.

The working configuration marks the GTT queue-control allocation executable, matching the allocation flags used by tinygrad's KFD runtime for its ring control storage. With that flag set, the isolated gfx1201 smoke created the queue, consumed the indirect buffer, wrote fence value one, destroyed the queue and unmapped and freed every allocation. Job `7f12d059129b216a8e58249e99a2ff14` returned 0. The unchanged gfx1151 smoke also passed in dual-architecture job `a3cd8b059824ae8af01f51c3357f395b`.

The gfx1201 result does not by itself prove which hardware or firmware layer requires the executable PTE attribute for the queue-control page. It does establish that non-executable queue-control storage is not a valid portable configuration for this native KFD path: tinygrad marks all KFD allocations executable, including the small GTT control allocation containing `read_dispatch_id` and `write_dispatch_id`.

Independent HIP controls on gfx1201 passed before native submission (`7a35fc5dadd53f298f3df6b7fb2dbd9b`) and after native cleanup (`9c76259ed62b70fa7389ad57ddb66fa1`). This shows that the passing native submission did not leave a queue or MES hang behind.
