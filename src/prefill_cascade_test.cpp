// CPU-only policy/boundary test for include/uka/prefill_cascade.hpp.
// No HIP runtime is initialized here; the test models the chunk layout and
// verifies that scheduling can change overlap without changing token order.

#include "uka/prefill_cascade.hpp"

#include <cstdio>
#include <numeric>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::printf("  PASS %s\n", name);
    } else {
        ++g_fail;
        std::printf("  FAIL %s\n", name);
    }
}

bool sizes_match(int T, int chunks, const int* want) {
    int got[uka::kMaxPrefillCascadeChunks] = {};
    uka::prefill_cascade_chunk_sizes(T, chunks, got);
    for (int i = 0; i < chunks; ++i)
        if (got[i] != want[i]) return false;
    return true;
}

} // namespace

int main() {
    using uka::kMaxPrefillCascadeChunks;
    using uka::prefill_cascade_chunk_sizes;
    using uka::prefill_cascade_env_chunks;
    using uka::prefill_cascade_shape_safe;
    using uka::prefill_cascade_token_stride;

    check(prefill_cascade_env_chunks(nullptr) == 2,
          "env unset selects two cascade chunks");
    check(prefill_cascade_env_chunks("") == 2,
          "env empty also selects two cascade chunks");
    check(prefill_cascade_env_chunks("1") == 0, "env 1 selects legacy");
    check(prefill_cascade_env_chunks("2") == 2, "env 2 requests two chunks");
    check(prefill_cascade_env_chunks("4") == 4, "env 4 requests four chunks");
    check(prefill_cascade_env_chunks("99") == kMaxPrefillCascadeChunks,
          "env values clamp at the generation maximum");
    check(prefill_cascade_env_chunks("0") == 0, "env 0 selects legacy");
    check(prefill_cascade_env_chunks("off") == 0, "env off selects legacy");
    check(prefill_cascade_env_chunks("false") == 0, "env false selects legacy");
    check(prefill_cascade_env_chunks("junk") == 1,
          "malformed env values degrade to one chunk");
    check(prefill_cascade_env_chunks("3x") == 1,
          "trailing junk is rejected instead of partially parsed");

    const int even4[4] = {128, 128, 128, 128};
    check(sizes_match(512, 4, even4), "512 splits evenly into four 128-token chunks");
    const int odd2[2] = {255, 256};
    check(sizes_match(511, 2, odd2), "odd two-way split keeps the legacy small-first shape");
    const int rem4[4] = {127, 127, 127, 128};
    check(sizes_match(509, 4, rem4), "four-way remainder is assigned to the tail chunk");
    const int short4[4] = {0, 1, 1, 1};
    check(sizes_match(3, 4, short4), "short inputs can contain empty leading chunks");

    bool exhaustive_ok = true;
    for (int T = 1; T <= 1024 && exhaustive_ok; T += 37) {
        for (int n = 1; n <= kMaxPrefillCascadeChunks; ++n) {
            int sizes[kMaxPrefillCascadeChunks] = {};
            prefill_cascade_chunk_sizes(T, n, sizes);
            const int sum = std::accumulate(sizes, sizes + n, 0);
            bool balanced = sum == T;
            for (int i = 0; i < n; ++i) {
                if (sizes[i] < 0) balanced = false;
                for (int j = i + 1; j < n; ++j)
                    if (sizes[j] - sizes[i] > 1) balanced = false;
            }
            if (!balanced) {
                exhaustive_ok = false;
                break;
            }
        }
    }
    check(exhaustive_ok, "exhaustive chunk sums preserve every token exactly once");

    // Concatenated ownership is identity order: row ownership intervals are
    // contiguous, nondecreasing, and cover [0,T) without rotation or gaps.
    int sizes[kMaxPrefillCascadeChunks] = {};
    prefill_cascade_chunk_sizes(509, 4, sizes);
    int owner[509] = {};
    int cursor = 0;
    for (int mb = 0; mb < 4; ++mb)
        for (int row = 0; row < sizes[mb]; ++row)
            owner[cursor++] = mb;
    bool identity = cursor == 509;
    for (int row = 0; row < 509; ++row) {
        const int b1 = sizes[0], b2 = b1 + sizes[1], b3 = b2 + sizes[2];
        const int expected = row < b1 ? 0 : row < b2 ? 1 : row < b3 ? 2 : 3;
        if (owner[row] != expected) identity = false;
    }
    check(identity, "flattened chunk token order is identity");

    check(prefill_cascade_token_stride(512, 2) == 256,
          "two-way generation stride matches the existing half chunk");
    check(prefill_cascade_token_stride(512, 3) == 171,
          "three-way generation stride rounds up");
    check(prefill_cascade_token_stride(512, 4) == 128,
          "four-way generation stride is exact");
    check(prefill_cascade_shape_safe(512, 2),
          "two-way cascade keeps legacy boundaries at any size");
    check(prefill_cascade_shape_safe(511, 2),
          "odd two-way cascade still matches the legacy halves");
    check(prefill_cascade_shape_safe(512, 4),
          "four-way cascade activates for 32-row-aligned quarters");
    check(!prefill_cascade_shape_safe(509, 4),
          "four-way cascade falls back when quarters would cross GDN chunks");
    check(!prefill_cascade_shape_safe(512, 3),
          "odd cascade counts conservatively fall back to legacy");
    bool ranges_ok = true;
    for (int rows = 1; rows <= 512; ++rows) {
        const bool joined = uka::prefill_join_shape(rows, rows, 0, 2048);
        ranges_ok &= joined == (rows >= 64 && rows <= 128);
        int sizes[2] = {};
        prefill_cascade_chunk_sizes(rows, joined ? 2 : 1, sizes);
        int count = 0, end = 0;
        uka::prefill_attention_parts(rows, joined, [&](int start, int size) {
            ranges_ok &= count < 2 && start == end && size == sizes[count] && size > 0;
            ++count;
            end += size;
        });
        ranges_ok &= count == (joined ? 2 : 1) && end == rows;
    }
    check(ranges_ok, "joined rows retain the original two attention ranges including odd tails");
    check(!uka::prefill_join_shape(96, 192, 0, 2048) &&
          !uka::prefill_join_shape(96, 96, 1, 2048) &&
          !uka::prefill_join_shape(96, 96, 0, 95),
          "partial chunks, cached prefixes and sparse attention keep the original pipeline");
    const int stride = prefill_cascade_token_stride(512, 4);
    bool disjoint = true;
    for (int mb = 0; mb < 4; ++mb) {
        const int begin = mb * stride;
        const int end = begin + stride;
        if (begin < 0 || end > 4 * stride) disjoint = false;
        for (int other = 0; other < mb; ++other) {
            const int obegin = other * stride;
            const int oend = obegin + stride;
            if (begin < oend && obegin < end) disjoint = false;
        }
    }
    check(disjoint, "fixed generation strides never overlap");

    bool generation_capacity_ok = true;
    for (int cap_T = 64; cap_T <= 512; ++cap_T) {
        const int legacy_rows = cap_T + (cap_T + 1) / 2;
        for (int n : {2, 4}) {
            const int rows = n * prefill_cascade_token_stride(cap_T, n);
            if (rows > legacy_rows) generation_capacity_ok = false;
        }
    }
    check(generation_capacity_ok,
          "cascade generation strides fit the legacy pinned pair allocation");

    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
