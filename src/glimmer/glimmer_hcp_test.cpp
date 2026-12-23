// CPU tests for the uka-hcp v3.3 contracts on the Muse Glimmer path.
//
// Every contract is exercised through the same adapter the GPU runner uses, so
// the CPU lane pins the gate, the fail-closed fallback and the DFlash-2
// transaction without needing a card.

#include "glimmer_hcp.hpp"

#include "uka/glimmer_graph.hpp"

#include <cstdint>
#include <memory>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace uka::glimmer;
namespace foundation = hcp::foundation;
namespace multidim = hcp::multidim;
namespace specialize = hcp::specialize;

int g_failures = 0;

#define CHECK(condition)                                                                  \
    do {                                                                                  \
        if (!(condition)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);     \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

GlimmerWeights small_weights(int64_t rows, int64_t cols, bool truncate = false) {
    GlimmerWeights weights;
    auto make = [&]() {
        auto storage = std::make_unique<GlimmerMatrixStorage>();
        storage->rows = rows;
        storage->cols = cols;
        storage->packed.assign(static_cast<size_t>(rows * cols / 2), 0);
        storage->scale_bits.assign(static_cast<size_t>(rows * (cols / kFractionalQ4GroupSize)),
                                   0);
        storage->offset_bits = storage->scale_bits;
        if (truncate) storage->packed.resize(storage->packed.size() - 1);
        const FractionalMatrix view = storage->view();
        weights.owned_matrices.push_back(std::move(storage));
        return view;
    };
    weights.embed_tokens = make();
    weights.lm_head = make();
    return weights;
}

struct FakeTarget final : SpecTarget {
    int64_t vocab() const override { return 4; }
    int64_t hidden() const override { return 2; }
    int64_t tap_count() const override { return 1; }
    int64_t context_limit() const override { return 32; }

    bool forward(std::span<const int32_t> tokens, int64_t start, std::span<float> logits,
                 std::span<float> taps, std::string&) override {
        last_start = start;
        last_rows = static_cast<int64_t>(tokens.size());
        for (float& value : logits) value = 0.0f;
        for (float& value : taps) value = 0.0f;
        return true;
    }

    void rollback(int64_t keep) override { rolled_back_to = keep; }

    int64_t last_start = -1;
    int64_t last_rows = 0;
    int64_t rolled_back_to = -1;
};

void s5_buckets_and_placement() {
    GlimmerConfig config;
    hcp::Adapter adapter(hcp::Mode::Auto, config, true, true, 32768);
    CHECK(adapter.catalog_ready());
    CHECK(adapter.validate_weights(small_weights(4, 512), hcp::Device::R9700));
    CHECK(adapter.active());

    const auto short_key = multidim::key(adapter.input({specialize::PlanPhase::Decode, 1, 1024}));
    CHECK(short_key.has_value());
    CHECK(short_key->validity.base.ctx_class ==
          static_cast<uint32_t>(multidim::Bucket::Short));
    const auto k2_key = multidim::key(adapter.input({specialize::PlanPhase::Decode, 1, 1025}));
    CHECK(k2_key.has_value());
    CHECK(k2_key->validity.base.ctx_class == static_cast<uint32_t>(multidim::Bucket::K2));

    CHECK(adapter.observe({specialize::PlanPhase::Decode, 1, 512}) ==
          multidim::Change::Rebuild);
    CHECK(adapter.last_subplan() == 1); // weights and KV are on the R9700
    CHECK(adapter.observe({specialize::PlanPhase::Decode, 1, 512}) == multidim::Change::Reuse);
    CHECK(adapter.observe({specialize::PlanPhase::Decode, 1, 1025}) ==
          multidim::Change::Rebuild);

    for (uint32_t rows : {2u, 4u, 8u, 16u}) {
        const auto key =
            multidim::key(adapter.input({specialize::PlanPhase::Verify, rows, 2048}));
        CHECK(key.has_value());
    }
    CHECK(hcp::verify_rows(2) && hcp::verify_rows(4) && hcp::verify_rows(8) &&
          hcp::verify_rows(16));
    CHECK(!hcp::verify_rows(3));
    CHECK(!multidim::key(adapter.input({specialize::PlanPhase::Verify, 3, 2048}))
               .has_value());
}

void s5_igpu_residency() {
    GlimmerConfig config;
    hcp::Adapter adapter(hcp::Mode::Auto, config, true, true, 32768);
    CHECK(adapter.validate_weights(small_weights(4, 512), hcp::Device::Igpu));
    CHECK(adapter.observe({specialize::PlanPhase::Decode, 1, 512}) ==
          multidim::Change::Rebuild);
    CHECK(adapter.last_subplan() == 2); // no peer transfer beats a local row
}

void s7_catalog_gate() {
    GlimmerConfig config;
    hcp::Adapter adapter(hcp::Mode::Auto, config, true, true, 32768);
    CHECK(adapter.catalog_ready());
    CHECK(adapter.kernel_ready(foundation::Op::MatVec, foundation::Arch::gfx1201,
                               specialize::PlanPhase::Decode, 6656, 6656,
                               hcp::Device::R9700));
    CHECK(adapter.kernel_ready(foundation::Op::Dense, foundation::Arch::gfx1151,
                               specialize::PlanPhase::Verify, 19968, 6656,
                               hcp::Device::Igpu));
    CHECK(!adapter.kernel_ready(foundation::Op::MatVec, foundation::Arch::gfx1201,
                                specialize::PlanPhase::Decode, 6656, 6656,
                                hcp::Device::Igpu));
    CHECK(!adapter.kernel_ready(foundation::Op::MatVec, foundation::Arch::gfx1201,
                                specialize::PlanPhase::Decode, 6656, 6528,
                                hcp::Device::R9700));
}

void s8_packed_q4_layout() {
    GlimmerConfig config;
    hcp::Adapter adapter(hcp::Mode::Auto, config, true, true, 32768);
    GlimmerWeights weights = small_weights(4, 512);
    CHECK(adapter.validate_weights(weights, hcp::Device::R9700));
    CHECK(adapter.matrices() == 2);
    CHECK(adapter.payload_bytes() == 2u * 4u * 256u);
    CHECK(adapter.contracts_ok());

    const auto view = adapter.view_of(weights.embed_tokens, 7, hcp::Device::R9700);
    CHECK(view.has_value());
    CHECK(view->payload(256) == 4u * 256u);
    const auto cost = foundation::conversion(*view, *view);
    CHECK(cost.has_value());
    CHECK(cost->kind == foundation::Conversion::None);
    CHECK(cost->read_bytes == 0 && cost->write_bytes == 0 && cost->transfer_bytes == 0);

    GlimmerWeights bad = small_weights(4, 512, true);
    CHECK(!adapter.validate_weights(bad, hcp::Device::R9700));
    CHECK(!adapter.contracts_ok());
    CHECK(!adapter.active());
    CHECK(!adapter.layout_error().empty());
}

void s10_transaction() {
    GlimmerConfig config;
    config.sliding_window = 4;
    config.slack_rows = 4;
    config.layers = 4;
    hcp::Adapter adapter(hcp::Mode::Auto, config, true, true, 32);
    CHECK(adapter.validate_weights(small_weights(4, 512), hcp::Device::R9700));
    CHECK(adapter.active());

    FakeTarget inner;
    hcp::TxTarget tx(inner, adapter, config, 0, 32);
    CHECK(tx.active());
    CHECK(tx.position() == 0);
    CHECK(tx.ring() == 0);

    std::string error;
    std::vector<int32_t> prompt(6, 1);
    std::vector<float> last(4, 0.0f);
    CHECK(tx.prefill(prompt, 0, last, {}, true, error));
    CHECK(tx.position() == 6);
    CHECK(tx.ring() == 6);

    std::vector<int32_t> block(4, 1);
    std::vector<float> logits(16, 0.0f);
    std::vector<float> taps(8, 0.0f);
    CHECK(tx.forward(block, 6, logits, taps, error));
    CHECK(tx.position() == 6); // the block is speculative until rollback
    tx.rollback(10);           // all four rows accepted
    CHECK(inner.rolled_back_to == 10);
    CHECK(tx.position() == 10);
    CHECK(tx.ring() == 2);

    CHECK(tx.forward(block, 10, logits, taps, error));
    tx.rollback(12); // two of four accepted
    CHECK(tx.position() == 12);
    CHECK(tx.ring() == 4);

    CHECK(tx.forward(block, 12, logits, taps, error));
    tx.rollback(12); // nothing accepted: the prefix cannot move
    CHECK(tx.position() == 12);
    CHECK(tx.ring() == 4);

    std::vector<int32_t> one(1, 1);
    std::vector<float> one_logits(4, 0.0f);
    std::vector<float> one_taps(2, 0.0f);
    CHECK(tx.forward(one, 12, one_logits, one_taps, error));
    CHECK(tx.position() == 13);
    CHECK(tx.ring() == 5);

    CHECK(adapter.s10_commits() == 2);
    CHECK(adapter.s10_plain() == 1);
    CHECK(adapter.s10_rollbacks() == 1);
    CHECK(adapter.s10_faults() == 0);

    // A forward at a position the committed state did not reach disables the
    // transaction instead of publishing a prefix that skipped a row.
    CHECK(tx.forward(one, 99, one_logits, one_taps, error));
    CHECK(!tx.active());
    CHECK(tx.faults() == 1);
    CHECK(adapter.s10_faults() == 1);
    CHECK(tx.position() == 13);
}

void fail_closed_fallback() {
    GlimmerConfig config;
    hcp::Adapter off(hcp::Mode::Off, config, true, true, 32768);
    CHECK(!off.active());
    CHECK(off.observe({specialize::PlanPhase::Decode, 1, 1}) == multidim::Change::Reuse);
    CHECK(off.s5_rebuilds() == 0 && off.s5_reuses() == 0 && off.s5_faults() == 0);

    bool ok = true;
    CHECK(nano::hcp::parse_mode("bogus", ok) == nano::hcp::Mode::Off);
    CHECK(!ok);
    CHECK(!nano::hcp::resolve_mode(std::string_view("bogus"), std::nullopt).has_value());
}

} // namespace

int main() {
    s5_buckets_and_placement();
    s5_igpu_residency();
    s7_catalog_gate();
    s8_packed_q4_layout();
    s10_transaction();
    fail_closed_fallback();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d HCP glimmer check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("glimmer hcp: all checks passed\n");
    return 0;
}
