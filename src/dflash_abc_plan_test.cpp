#include "uka/dflash_abc_plan.hpp"
#include "uka/dflash2_config.hpp"
#include "uka/tree_spec.hpp"

#include <cstdio>
#include <string>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #cond); \
        return 1; \
    } \
} while (0)

namespace {

int test_virtual_layout(int context_len, int hist_len, int local_len) {
    const int pos0 = 20000;
    uka::DflashAbcPlan plan;
    std::string err;
    CHECK(uka::dflash_abc_make_plan(uka::DflashAbcPlanMode::BVirt, pos0,
                                    hist_len, local_len, context_len,
                                    35, 5000, plan, err));
    CHECK(err.empty());
    CHECK(plan.nspans == 2);
    CHECK(plan.virtual_rope);
    CHECK(plan.draft_base_pos == context_len);
    CHECK(plan.spans[0].source_start == 35);
    CHECK(plan.spans[0].rows == hist_len);
    CHECK(plan.spans[0].write_start == 0);
    CHECK(plan.spans[0].rope_start == 0);
    CHECK(plan.spans[1].source_start == pos0 - local_len);
    CHECK(plan.spans[1].rows == local_len);
    CHECK(plan.spans[1].write_start == hist_len);
    CHECK(plan.spans[1].rope_start == hist_len);
    CHECK(plan.spans[1].rope_start + plan.spans[1].rows == context_len);
    for (int i = 0; i < plan.nspans; ++i) {
        CHECK(plan.spans[i].source_start + plan.spans[i].rows <= pos0);
        CHECK(plan.spans[i].write_start >= 0);
        CHECK(plan.spans[i].write_start + plan.spans[i].rows <= context_len);
    }
    return 0;
}

int test_zero_future_leakage() {
    uka::DflashAbcPlan plan;
    std::string err;
    CHECK(!uka::dflash_abc_make_plan(uka::DflashAbcPlanMode::BVirt, 20000,
                                     512, 1536, 2048,
                                     19500, 5000, plan, err));
    CHECK(!err.empty());
    err.clear();
    CHECK(!uka::dflash_abc_make_plan(uka::DflashAbcPlanMode::BVirt, 1200,
                                     512, 1536, 2048,
                                     35, 5000, plan, err));
    CHECK(!err.empty());
    err.clear();
    CHECK(uka::dflash_abc_make_plan(uka::DflashAbcPlanMode::BVirt, 20000,
                                    512, 1536, 2048,
                                    35, 5000, plan, err));
    for (int i = 0; i < plan.nspans; ++i) {
        CHECK(plan.spans[i].source_start + plan.spans[i].rows <= 20000);
    }
    CHECK(plan.draft_base_pos == 2048);
    return 0;
}

int test_equal_attention_control_layout() {
    uka::DflashAbcPlan a;
    uka::DflashAbcPlan b;
    std::string err;
    constexpr int pos0 = 20000;
    CHECK(uka::dflash_abc_make_plan(uka::DflashAbcPlanMode::A, pos0,
                                    512, 2048, 2560,
                                    35, 5000, a, err));
    CHECK(a.nspans == 1);
    CHECK(a.spans[0].source_start == pos0 - 2560);
    CHECK(a.spans[0].rows == 2560);
    CHECK(a.draft_base_pos == pos0);
    CHECK(uka::dflash_abc_make_plan(uka::DflashAbcPlanMode::BVirt, pos0,
                                    512, 2048, 2560,
                                    35, 5000, b, err));
    CHECK(b.spans[0].rows + b.spans[1].rows == 2560);
    CHECK(b.spans[1].rows == 2048);
    CHECK(b.draft_base_pos == 2560);
    return 0;
}

int test_tree_positions_and_masks() {
    uka::TreeSpec t{};
    constexpr int base = 2560;
    t.n_nodes = 3;
    t.max_depth = 2;
    t.base_pos = base;
    t.tokens[0] = 10; t.tokens[1] = 11; t.tokens[2] = 12;
    t.parent[0] = -1; t.parent[1] = 0; t.parent[2] = 1;
    t.depth[0] = 0; t.depth[1] = 1; t.depth[2] = 2;
    t.ancestor_mask[0] = 1u; t.ancestor_mask[1] = 3u; t.ancestor_mask[2] = 7u;
    t.conv_src[0][0] = -3; t.conv_src[0][1] = -2; t.conv_src[0][2] = -1; t.conv_src[0][3] = 0;
    t.conv_src[1][0] = -2; t.conv_src[1][1] = -1; t.conv_src[1][2] = 0;  t.conv_src[1][3] = 1;
    t.conv_src[2][0] = -1; t.conv_src[2][1] = 0;  t.conv_src[2][2] = 1;  t.conv_src[2][3] = 2;
    t.position_ids[0] = base; t.position_ids[1] = base + 1; t.position_ids[2] = base + 2;
    t.path_indices[0] = 0; t.path_indices[1] = 1; t.path_indices[2] = 2;
    t.score[0] = 0.0f; t.score[1] = -0.2f; t.score[2] = -0.4f;
    t.valid_mask = 7u;
    t.leaf_mask = 4u;
    t.spine_mask = 7u;
    CHECK(uka::tree_spec_validate(t));
    for (int i = 0; i < t.n_nodes; ++i) {
        CHECK(t.position_ids[i] == base + t.depth[i]);
        CHECK(t.position_ids[i] >= base);
        for (int j = i + 1; j < t.n_nodes; ++j) CHECK(t.position_ids[i] != t.position_ids[j]);
    }
    for (int q = 0; q < 8; ++q) {
        for (int k = 0; k < 8; ++k) {
            CHECK(uka::dflash2_block_attention_allowed(q, k, true) == (k <= q));
        }
    }
    return 0;
}

} // namespace

int main() {
    if (int rc = test_virtual_layout(2048, 512, 1536)) return rc;
    if (int rc = test_virtual_layout(2560, 512, 2048)) return rc;
    if (int rc = test_zero_future_leakage()) return rc;
    if (int rc = test_equal_attention_control_layout()) return rc;
    if (int rc = test_tree_positions_and_masks()) return rc;
    std::puts("uka-dflash-abc-plan-test: PASS");
    return 0;
}
