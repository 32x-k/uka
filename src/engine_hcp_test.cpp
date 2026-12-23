// CPU tests for the uka-hcp v3.3 contracts on the Qwen3.8-Flash-Next and
// Qwen4-35B-A3B-MIX1 engine paths.
//
// Every contract is exercised through the same adapter the engine uses, so the
// CPU lane pins the gate, the fail-closed fallback and the speculative
// transaction without needing a card.

#include "engine_hcp.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

using namespace uka::engine::hcp;
namespace foundation = nano::hcp::foundation;
namespace multidim = nano::hcp::multidim;
namespace specialize = nano::hcp::specialize;

int g_failures = 0;

#define CHECK(condition)                                                                  \
    do {                                                                                  \
        if (!(condition)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);     \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

// Qwen3.8-Flash-Next: 48 layers, 2560 hidden, 512-wide routed experts, all
// weights resident on the R9700.
Adapter exl3_adapter(Mode mode = Mode::Auto) {
    return Adapter(mode, Model::Exl3Int8, Packing::Exl3, 48, 2560, 512, 0, 4096, true,
                   true);
}

// Qwen4-35B-A3B-MIX1: 40 layers, 2560 hidden, 512-wide routed experts, 10 KV
// layers offloaded to the 8060S helper.
Adapter mix_adapter(Mode mode = Mode::Auto) {
    return Adapter(mode, Model::MXFP4, Packing::Mad1Iqr, 40, 2560, 512, 10, 4096, true,
                   true);
}

// One EXL3 matrix at 4 bpw: 256-element tiles of 16*rate bytes.
PackedProof exl3_proof(int64_t rows, int64_t cols, int rate) {
    const uint64_t trellis = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) *
                             static_cast<uint64_t>(rate) / 16;
    // The trellis is followed by the input and output Hadamard sign vectors,
    // one fp16 per column and per row.
    const uint64_t header = 2u * (uint64_t(cols) + uint64_t(rows));
    return PackedProof{rows, cols, rate, trellis + header, header};
}

// One MAD1 IQR matrix: 2048-element tiles of 256*rate bytes.
PackedProof iqr_proof(int64_t rows, int64_t cols, int bits) {
    return PackedProof{rows, cols, bits,
                       static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) *
                           static_cast<uint64_t>(bits) / 8,
                       0};
}

void s8_payload_proof() {
    {
        auto adapter = exl3_adapter();
        CHECK(adapter.check_packed(exl3_proof(2560, 2560, 8), 1, Device::R9700));
        CHECK(adapter.check_packed(exl3_proof(512, 2560, 8), 2, Device::R9700));
        CHECK(adapter.check_packed(exl3_proof(512, 2560, 6), 3, Device::R9700));
        adapter.finish_layout();
        CHECK(adapter.layout_ok());
        CHECK(adapter.matrices() == 3);
        const uint64_t expected = 2560ull * 2560 * 8 / 16 + 2 * (2560 + 2560) +
                                  512ull * 2560 * 8 / 16 + 2 * (512 + 2560) +
                                  512ull * 2560 * 6 / 16 + 2 * (512 + 2560);
        CHECK(adapter.payload_bytes() == expected);
        // A view whose declared payload is one tile short is refused.
        auto bad = exl3_proof(512, 2560, 8);
        bad.packed_bytes -= 16 * 8;
        CHECK(!adapter.check_packed(bad, 4, Device::R9700));
        CHECK(!adapter.layout_ok());
        CHECK(!adapter.layout_error().empty());
    }
    {
        // The sign-vector header is part of the contract: a payload that
        // claims the trellis alone is refused, and so is a header that does
        // not match the matrix geometry.
        auto adapter = exl3_adapter();
        auto no_header = exl3_proof(512, 2560, 8);
        no_header.packed_bytes -= no_header.header_bytes;
        no_header.header_bytes = 0;
        CHECK(!adapter.check_packed(no_header, 1, Device::R9700));
        CHECK(!adapter.layout_ok());
        auto wide_header = exl3_proof(512, 2560, 8);
        wide_header.header_bytes += 2;
        wide_header.packed_bytes += 2;
        CHECK(!adapter.check_packed(wide_header, 1, Device::R9700));
    }
    {
        auto adapter = mix_adapter();
        CHECK(adapter.check_packed(iqr_proof(512, 2560, 4), 1, Device::R9700));
        adapter.finish_layout();
        CHECK(adapter.layout_ok());
        CHECK(adapter.matrices() == 1);
        CHECK(adapter.payload_bytes() == 512ull * 2560 * 4 / 8);
        // A partial tile row is refused instead of rounded.
        auto partial = iqr_proof(512, 2560, 4);
        partial.cols = 2500;
        CHECK(!adapter.check_packed(partial, 2, Device::R9700));
    }
    // A checkpoint with no packed matrix at all keeps S8 vacuous, not failing.
    {
        auto adapter = Adapter(Mode::Auto, Model::MXFP4, Packing::None, 40, 2560, 512, 0,
                               4096, true, true);
        adapter.finish_layout();
        CHECK(adapter.layout_ok());
        CHECK(adapter.active());
        CHECK(adapter.summary().find("s8=n/a") != std::string::npos);
    }
}

void s7_catalog_gate() {
    for (auto adapter : {exl3_adapter(), mix_adapter()}) {
        adapter.check_packed(adapter.packing() == Packing::Exl3 ? exl3_proof(512, 2560, 8)
                                                                : iqr_proof(512, 2560, 4),
                             1, Device::R9700);
        adapter.finish_layout();
        CHECK(adapter.catalog_ready());
        CHECK(adapter.contracts_ok());
        CHECK(adapter.active());
        CHECK(adapter.kernel_ready(foundation::Op::Moe, foundation::Arch::gfx1201,
                                   specialize::PlanPhase::Decode, 512, 2560, Device::R9700));
        CHECK(adapter.kernel_ready(foundation::Op::MatVec, foundation::Arch::gfx1201,
                                   specialize::PlanPhase::Verify, 2560, 2560,
                                   Device::R9700));
        CHECK(adapter.kernel_ready(foundation::Op::Dense, foundation::Arch::gfx1151,
                                   specialize::PlanPhase::Prefill, 2560, 2560, Device::Igpu));
        // Geometry that is not a multiple of the tile width is not executable.
        CHECK(!adapter.kernel_ready(foundation::Op::Moe, foundation::Arch::gfx1201,
                                    specialize::PlanPhase::Decode, 512, 2500,
                                    Device::R9700));
    }
}

void s5_multidim_key() {
    {
        auto adapter = exl3_adapter();
        adapter.check_packed(exl3_proof(512, 2560, 8), 1, Device::R9700);
        adapter.finish_layout();
        CHECK(adapter.observe({specialize::PlanPhase::Decode, 1, 200}) ==
              multidim::Change::Rebuild);
        CHECK(adapter.observe({specialize::PlanPhase::Decode, 1, 200}) ==
              multidim::Change::Reuse);
        CHECK(adapter.observe({specialize::PlanPhase::Verify, 4, 200}) ==
              multidim::Change::Rebuild);
        CHECK(adapter.observe({specialize::PlanPhase::Verify, 4, 200}) ==
              multidim::Change::Reuse);
        // A 3-row verify cannot be keyed by the contract: counted, not claimed.
        const uint64_t skipped = adapter.s5_skipped();
        CHECK(adapter.observe({specialize::PlanPhase::Verify, 3, 200}) ==
              multidim::Change::Reuse);
        CHECK(adapter.s5_skipped() == skipped + 1);
        CHECK(adapter.last_subplan() == 1); // the R9700 spelling
        CHECK(adapter.last_ns() > 0.0);
        CHECK(adapter.s5_rebuilds() == 2);
        CHECK(adapter.s5_reuses() == 2);
        // The first prefill of a session starts at position zero; the key is
        // the covered KV length, so that shape must not fault the lane.
        const uint64_t faults = adapter.s5_faults();
        CHECK(adapter.observe({specialize::PlanPhase::Prefill, 8, 0}) ==
              multidim::Change::Rebuild);
        CHECK(adapter.s5_faults() == faults);
        CHECK(adapter.observe({specialize::PlanPhase::Prefill, 8, 0}) ==
              multidim::Change::Reuse);
    }
    {
        // MIX1 offloads 10 KV layers, so the helper is a real alternative and
        // its round trip makes the R9700 spelling win.
        auto adapter = mix_adapter();
        adapter.check_packed(iqr_proof(512, 2560, 4), 1, Device::R9700);
        adapter.finish_layout();
        CHECK(adapter.observe({specialize::PlanPhase::Decode, 1, 200}) ==
              multidim::Change::Rebuild);
        CHECK(adapter.last_subplan() == 1);
        const auto in = adapter.input({specialize::PlanPhase::Decode, 1, 200});
        CHECK(in.signature.kv == Device::Igpu);
        CHECK(in.links[size_t(Device::R9700)][size_t(Device::Igpu)].write.has_value());
        CHECK(*in.links[size_t(Device::R9700)][size_t(Device::Igpu)].write > 0.0);
        // The context bucket follows the sequence: 200 and 12000 are different
        // subplans even though the shape is identical.
        CHECK(adapter.observe({specialize::PlanPhase::Decode, 1, 3000}) ==
              multidim::Change::Rebuild);
    }
}

void s10_transaction() {
    auto adapter = exl3_adapter();
    adapter.check_packed(exl3_proof(512, 2560, 8), 1, Device::R9700);
    adapter.finish_layout();

    // A partial accept publishes exactly the accepted prefix.
    {
        Tx tx(adapter, 100, 3996, 4096, 4096);
        CHECK(tx.active());
        CHECK(tx.begin(4));
        tx.commit(2, false);
        CHECK(adapter.s10_commits() == 1);
        CHECK(adapter.s10_rollbacks() == 0);
        CHECK(adapter.s10_faults() == 0);
    }
    // A fully rejected block rolls back and cannot advance the position.
    {
        Tx tx(adapter, 100, 3996, 4096, 4096);
        CHECK(tx.active());
        CHECK(tx.begin(4));
        CHECK(tx.position() == 100);
        tx.rollback();
        CHECK(adapter.s10_rollbacks() == 1);
        CHECK(adapter.s10_commits() == 1);
        CHECK(tx.position() == 100);
    }
    // A block wider than the remaining context cannot open.
    {
        Tx tx(adapter, 4090, 6, 4096, 4096);
        CHECK(!tx.begin(8));
        CHECK(adapter.s10_faults() == 1);
    }
    // A zero-accept commit is a contract fault, never a silent advance.
    {
        Tx tx(adapter, 200, 3896, 4096, 4096);
        CHECK(tx.begin(4));
        tx.commit(0, false);
        CHECK(adapter.s10_faults() == 2);
        CHECK(adapter.s10_commits() == 1);
    }
    // A plain single row commits as the plain counter.
    {
        Tx tx(adapter, 300, 3796, 4096, 4096);
        CHECK(tx.begin(1));
        tx.commit(1, true);
        CHECK(adapter.s10_plain() == 1);
    }
}

void fail_closed_fallback() {
    // `off` never claims a contract, and no counter moves.
    {
        auto adapter = exl3_adapter(Mode::Off);
        CHECK(!adapter.active());
        CHECK(adapter.status() == "off");
        CHECK(adapter.observe({specialize::PlanPhase::Decode, 1, 200}) ==
              multidim::Change::Reuse);
        CHECK(adapter.s5_rebuilds() == 0);
        Tx tx(adapter, 0, 4096, 4096, 4096);
        CHECK(!tx.active());
    }
    // A layout fault disables the whole accounting, not just S8.
    {
        auto adapter = exl3_adapter();
        auto bad = exl3_proof(512, 2560, 8);
        bad.packed_bytes -= 8;
        CHECK(!adapter.check_packed(bad, 1, Device::R9700));
        adapter.finish_layout();
        CHECK(!adapter.active());
        CHECK(adapter.status().find("off") != std::string::npos);
        CHECK(adapter.observe({specialize::PlanPhase::Decode, 1, 200}) ==
              multidim::Change::Reuse);
        CHECK(adapter.s5_rebuilds() == 0);
        Tx tx(adapter, 0, 4096, 4096, 4096);
        CHECK(!tx.active());
    }
}

} // namespace

int main() {
    s8_payload_proof();
    s7_catalog_gate();
    s5_multidim_key();
    s10_transaction();
    fail_closed_fallback();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d HCP engine check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("engine hcp: all checks passed\n");
    return 0;
}
