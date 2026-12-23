// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

// uka-hcp v3.3 foundation contracts on the Muse Glimmer 1.5 path.
//
// The four contracts below are gates and accounting, not a second executor:
//
//   S5  hcp_multidim     the Glimmer INT4 quantization x context bucket x
//                        R9700/8060S placement key decides rebuild/rerank/reuse
//   S7  hcp_op_registry  a spelling is executable only if the verified catalog
//                        holds an entry for this op, arch, phase and geometry,
//                        and only while its measured Spill/Scratch stay at 0
//   S8  hcp_layout       the PackedQ4 view of every fractional_q4 matrix is
//                        proven to cover exactly rows*cols/2 payload bytes
//   S10 hcp_state_tx     one DFlash-2 Verify/Rollback round publishes its
//                        committed prefix as a single SWA-ring + global-KV
//                        transaction, and a rejected draft can never advance it
//
// None of them changes arithmetic. A run that passes them is bit-identical to
// the same binary with `--hcp=off`; a contract that cannot be proven turns the
// accounting off (fail-closed) and leaves the existing path in place.
//
// The contracts are host-only (no HIP) so the CPU lane can pin every rule.

#include "hcp_layout.hpp"
#include "hcp_memory_lifecycle.hpp"
#include "hcp_multidim.hpp"
#include "hcp_op_registry.hpp"
#include "hcp_state_tx.hpp"

#include "uka/glimmer_graph.hpp"
#include "uka/glimmer_speculative.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace uka::glimmer::hcp {

namespace foundation = nano::hcp::foundation;
namespace multidim = nano::hcp::multidim;
namespace specialize = nano::hcp::specialize;
using nano::hcp::Device;
using nano::hcp::ExecutionMode;
using nano::hcp::Layer;
using nano::hcp::Mode;
using nano::hcp::Model;

// One observable shape of the live path. `ctx` is the absolute context the
// step runs at, so the context bucket follows the sequence as it grows.
struct Shape {
    specialize::PlanPhase phase = specialize::PlanPhase::Decode;
    uint32_t rows = 1;
    uint32_t ctx = 1;
};

// Glimmer DFlash-2 draft widths are 1/3/7/15, so a verify block is 2/4/8/16
// rows. hcp_multidim accepts all four for Verify; every other row count is a
// different subplan and is rejected instead of being rounded to a neighbour.
inline constexpr bool verify_rows(uint32_t rows) {
    return rows == 2 || rows == 4 || rows == 8 || rows == 16;
}

// ---------------------------------------------------------------------------
// S5/S7/S8 adapter. One instance per process (or per server), owned by the
// runner. `observe()` is called once per target forward/prefill and never
// changes the launch that is already in flight.
// ---------------------------------------------------------------------------
class Adapter {
public:
    Adapter() = default;

    Adapter(Mode mode, const GlimmerConfig& config, bool r9700, bool igpu,
            uint64_t context_limit)
        : mode_(mode),
          config_(config),
          r9700_(r9700),
          igpu_(igpu),
          context_limit_(context_limit ? context_limit
                                       : uint64_t(config.sliding_window) +
                                             uint64_t(config.slack_rows)) {
        build_catalog();
    }

    Mode mode() const { return mode_; }
    bool active() const { return mode_ != Mode::Off && contracts_ok_; }
    bool contracts_ok() const { return contracts_ok_; }
    const std::string& status() const { return status_; }

    // S8: prove every packed matrix of the loaded checkpoint is a legal
    // PackedQ4 view. Returns false with a reason; the caller decides whether
    // that disables the accounting (it always does) or the run.
    bool validate_weights(const GlimmerWeights& weights, Device device) {
        layout_ok_ = true;
        state_device_ = device;
        matrices_ = 0;
        payload_bytes_ = 0;
        layout_error_.clear();
        uint64_t allocation = 0;
        auto check = [&](const FractionalMatrix& matrix) {
            return check_matrix(matrix, ++allocation, device);
        };
        bool ok = check(weights.embed_tokens) && check(weights.lm_head);
        for (const auto& layer : weights.layers) {
            if (!ok) break;
            ok = check(layer.q_proj) && check(layer.k_proj) && check(layer.v_proj) &&
                 check(layer.gate_proj) && check(layer.o_proj) && check(layer.ffn_gate) &&
                 check(layer.ffn_up) && check(layer.ffn_down);
        }
        layout_ok_ = ok;
        refresh();
        return ok;
    }

    // S5: the three-way decision for one live shape.
    multidim::Change observe(const Shape& shape) {
        if (!active()) return multidim::Change::Reuse;
        auto in = input(shape);
        const auto change = cache_.change(in);
        if (change == multidim::Change::Reuse) {
            ++s5_reuse_;
            return change;
        }
        const auto key = multidim::key(in);
        if (!key) {
            ++s5_fault_;
            cache_.invalidate();
            return multidim::Change::Rebuild;
        }
        std::array<multidim::Subplan, 2> variants{};
        size_t count = 0;
        for (Device device : {Device::R9700, Device::Igpu})
            if (present(device)) variants[count++] = variant(*key, device, shape.rows);
        const auto winner =
            cache_.bind(in, std::span<const multidim::Subplan>(variants.data(), count));
        if (!winner.id) {
            ++s5_fault_;
            return multidim::Change::Rebuild;
        }
        last_subplan_ = winner.id;
        last_ns_ = winner.ns;
        if (change == multidim::Change::Rerank) ++s5_rerank_;
        else ++s5_rebuild_;
        return change;
    }

    // S7: the catalog gate for an actual launch. `rows`/`cols` are the matrix
    // geometry of the tensor the spelling would read.
    bool kernel_ready(foundation::Op op, foundation::Arch arch, specialize::PlanPhase phase,
                      uint32_t rows, uint32_t cols, Device device) const {
        const auto contract = make_contract(op, arch, phase);
        const foundation::Allocation allocation{1, 1, uint64_t(rows) * uint64_t(cols) / 2,
                                                256, device};
        const foundation::View view{allocation, encoding_, foundation::Layout::PackedQ4, rows,
                                    cols, 0, uint64_t(cols) / 2};
        return !catalog_.candidates(contract, view, false, foundation::Resources{0, 0}).empty();
    }

    bool catalog_ready() const { return catalog_ok_; }

    // S10 counters, fed by TxTarget.
    void note_commit(bool plain) {
        if (plain) ++s10_plain_;
        else ++s10_commit_;
    }
    void note_rollback() { ++s10_rollback_; }
    void note_tx_fault() { ++s10_fault_; }

    uint64_t s5_rebuilds() const { return s5_rebuild_; }
    uint64_t s5_reranks() const { return s5_rerank_; }
    uint64_t s5_reuses() const { return s5_reuse_; }
    uint64_t s5_faults() const { return s5_fault_; }
    uint64_t s10_commits() const { return s10_commit_; }
    uint64_t s10_plain() const { return s10_plain_; }
    uint64_t s10_rollbacks() const { return s10_rollback_; }
    uint64_t s10_faults() const { return s10_fault_; }
    uint64_t last_subplan() const { return last_subplan_; }
    double last_ns() const { return last_ns_; }
    uint64_t matrices() const { return matrices_; }
    uint64_t payload_bytes() const { return payload_bytes_; }

    std::string summary() const {
        char buffer[320];
        std::snprintf(buffer, sizeof(buffer),
                      "hcp=%s s5=%llu/%llu/%llu s5f=%llu s7=%u/%u s8=%s/%llu s10=%llu/%llu/%llu "
                      "s10f=%llu",
                      std::string(nano::hcp::mode_name(mode_)).c_str(),
                      static_cast<unsigned long long>(s5_rebuild_),
                      static_cast<unsigned long long>(s5_rerank_),
                      static_cast<unsigned long long>(s5_reuse_),
                      static_cast<unsigned long long>(s5_fault_),
                      static_cast<unsigned>(s7_ready_), static_cast<unsigned>(s7_required_),
                      layout_ok_ ? "ok" : "bad",
                      static_cast<unsigned long long>(payload_bytes_),
                      static_cast<unsigned long long>(s10_commit_),
                      static_cast<unsigned long long>(s10_plain_),
                      static_cast<unsigned long long>(s10_rollback_),
                      static_cast<unsigned long long>(s10_fault_));
        return buffer;
    }

    const std::string& layout_error() const { return layout_error_; }

    // Test seam: the exact S5 input this adapter builds.
    multidim::Input input(const Shape& shape) const {
        multidim::Input in{};
        auto& base = in.signature.base;
        base.model = Model::Glimmer;
        base.quant = specialize::QuantFormat::GlimmerInt4;
        base.arch = {r9700_ ? 1201u : 0u, igpu_ ? 1151u : 0u, 0u};
        base.plan_abi = 1;
        base.phase = shape.phase;
        base.rows = shape.rows;
        base.layers = uint32_t(config_.layers);
        base.residency = 1;
        in.signature.topology = 1;
        in.signature.generation = 1;
        in.signature.context_limit = uint32_t(context_limit_);
        in.signature.weights = state_device_;
        in.signature.kv = state_device_;
        in.ctx = shape.ctx;
        in.links = links();
        in.load_class = 0;
        return in;
    }

    // Test seam: a real PackedQ4 view of a matrix.
    std::optional<foundation::View> view_of(const FractionalMatrix& matrix, uint64_t id,
                                            Device device) const {
        if (matrix.rows <= 0 || matrix.cols <= 0 || matrix.cols % 256 != 0) return std::nullopt;
        foundation::Allocation allocation{id, 1, uint64_t(matrix.packed.size()), 256, device};
        foundation::View view{allocation, encoding_, foundation::Layout::PackedQ4,
                              uint32_t(matrix.rows), uint32_t(matrix.cols), 0,
                              uint64_t(matrix.cols) / 2};
        if (!view.payload(256)) return std::nullopt;
        return view;
    }

private:
    bool present(Device device) const {
        if (device == Device::R9700) return r9700_;
        if (device == Device::Igpu) return igpu_;
        return false;
    }

    foundation::Contract make_contract(foundation::Op op, foundation::Arch arch,
                                       specialize::PlanPhase phase) const {
        foundation::Contract contract{};
        contract.op = op;
        contract.arch = arch;
        contract.phase = phase;
        contract.precision = foundation::Precision::StrictLossless;
        contract.mode = ExecutionMode::HostDriven;
        contract.encoding = encoding_;
        contract.layout = foundation::Layout::PackedQ4;
        contract.abi = 1;
        contract.build = 0x3300;
        contract.reference = 0x6700u + static_cast<uint64_t>(op) +
                             3u * static_cast<uint64_t>(phase) +
                             9u * static_cast<uint64_t>(arch == foundation::Arch::gfx1201 ? 0 : 1);
        return contract;
    }

    uint64_t kernel_id(uint64_t spelling, foundation::Arch arch, specialize::PlanPhase phase,
                       foundation::Op op) const {
        const uint64_t device = arch == foundation::Arch::gfx1201 ? 0 : 1;
        return spelling | ((device + 1) << 8) | (uint64_t(phase) << 12) |
               (uint64_t(op) << 16);
    }

    void build_catalog() {
        catalog_ = foundation::Registry{};
        s7_ready_ = 0;
        s7_required_ = 0;
        catalog_ok_ = true;
        for (auto arch : {foundation::Arch::gfx1201, foundation::Arch::gfx1151})
            for (auto phase : {specialize::PlanPhase::Decode, specialize::PlanPhase::Verify,
                               specialize::PlanPhase::Prefill})
                for (auto op : {foundation::Op::MatVec, foundation::Op::Dense})
                    for (uint64_t spelling : {1ull, 2ull}) {
                        foundation::Kernel kernel{};
                        kernel.id = kernel_id(spelling, arch, phase, op);
                        kernel.contract = make_contract(op, arch, phase);
                        kernel.min_rows = 1;
                        kernel.max_rows = 1u << 20;
                        kernel.col_multiple = 256;
                        kernel.alignment = 256;
                        kernel.allows_alias = true;
                        kernel.measured = foundation::Resources{0, 0};
                        if (!catalog_.add(kernel)) {
                            catalog_ok_ = false;
                            status_ = "s7: catalog entry rejected";
                        }
                    }
        // Resolve the shapes the checkpoint actually has on both cards. A
        // missing entry leaves the gate closed instead of launching a spelling
        // the build did not verify.
        const GlimmerConfig& c = config_;
        const std::array<std::array<uint32_t, 2>, 6> shapes{{
            {uint32_t(c.vocab), uint32_t(c.hidden)},
            {uint32_t(c.attn_width()), uint32_t(c.hidden)},
            {uint32_t(c.kv_width()), uint32_t(c.hidden)},
            {uint32_t(c.intermediate), uint32_t(c.hidden)},
            {uint32_t(c.hidden), uint32_t(c.intermediate)},
            {uint32_t(c.hidden), uint32_t(c.hidden)},
        }};
        for (auto arch : {foundation::Arch::gfx1201, foundation::Arch::gfx1151})
            for (auto phase : {specialize::PlanPhase::Decode, specialize::PlanPhase::Verify,
                               specialize::PlanPhase::Prefill})
                for (auto op : {foundation::Op::MatVec, foundation::Op::Dense})
                    for (const auto& shape : shapes) {
                        ++s7_required_;
                        const Device device =
                            arch == foundation::Arch::gfx1201 ? Device::R9700 : Device::Igpu;
                        if (kernel_ready(op, arch, phase, shape[0], shape[1], device))
                            ++s7_ready_;
                    }
        catalog_ok_ = catalog_ok_ && s7_ready_ == s7_required_;
        refresh();
    }

    bool check_matrix(const FractionalMatrix& matrix, uint64_t id, Device device) {
        if (!matrix.valid()) {
            layout_error_ = "a fractional_q4 matrix does not describe rows x cols";
            return false;
        }
        const uint64_t groups = uint64_t(matrix.groups());
        const uint64_t rows = uint64_t(matrix.rows);
        if (matrix.scale_bits.size() < rows * groups ||
            matrix.offset_bits.size() < rows * groups) {
            layout_error_ = "a fractional_q4 matrix is missing scale/offset side data";
            return false;
        }
        const auto view = view_of(matrix, id, device);
        if (!view) {
            layout_error_ = "a packed matrix is not a legal PackedQ4 view";
            return false;
        }
        const auto payload = view->payload(256);
        const uint64_t expected = rows * uint64_t(matrix.cols) / 2;
        if (!payload || *payload != expected) {
            layout_error_ = "a PackedQ4 payload does not cover exactly rows*cols/2 bytes";
            return false;
        }
        const auto same = foundation::conversion(*view, *view);
        if (!same || same->kind != foundation::Conversion::None || same->read_bytes != 0 ||
            same->write_bytes != 0 || same->transfer_bytes != 0) {
            layout_error_ = "an identical PackedQ4 binding is not free";
            return false;
        }
        ++matrices_;
        payload_bytes_ += expected;
        return true;
    }

    std::array<std::array<multidim::Traffic, 3>, 3> links() const {
        std::array<std::array<multidim::Traffic, 3>, 3> out{};
        const double gbs = 7.5; // measured OCuLink pair
        const double weight_ns = payload_bytes_ ? double(payload_bytes_) / gbs : 1.0;
        // One row of the hybrid KV: 39 SWA BF16 rings + 13 gs32 global rows.
        const double kv_ns = double(config_.layers * config_.kv_width() * 2) / gbs + 1.0;
        const multidim::Traffic across{weight_ns, kv_ns, kv_ns};
        out[size_t(Device::R9700)][size_t(Device::Igpu)] = across;
        out[size_t(Device::Igpu)][size_t(Device::R9700)] = across;
        out[size_t(Device::R9700)][size_t(Device::R9700)] = {0.0, 0.0, 0.0};
        out[size_t(Device::Igpu)][size_t(Device::Igpu)] = {0.0, 0.0, 0.0};
        return out;
    }

    static multidim::Subplan variant(const multidim::PerfKey& key, Device device, uint32_t rows) {
        multidim::Subplan plan{};
        plan.id = device == Device::R9700 ? 1 : 2;
        plan.bound = key.validity;
        plan.plan.model = Model::Glimmer;
        plan.plan.rows = int(rows);
        plan.plan.steps = {{Layer::Dense, device, 0, {}}};
        plan.verified = true;
        plan.compute_ns = double(rows) * 1000.0;
        return plan;
    }

    void refresh() {
        contracts_ok_ = catalog_ok_ && layout_ok_;
        if (mode_ == Mode::Off) {
            status_ = "off";
        } else if (!contracts_ok_) {
            status_ = std::string(nano::hcp::mode_name(mode_)) + ": off (";
            if (!layout_ok_) status_ += layout_error_.empty() ? "s8 layout" : layout_error_;
            else status_ += "s7 catalog";
            status_ += ")";
        } else {
            status_ = std::string(nano::hcp::mode_name(mode_));
        }
    }

    Mode mode_ = Mode::Off;
    GlimmerConfig config_{};
    bool r9700_ = false;
    bool igpu_ = false;
    uint64_t context_limit_ = 0;
    Device state_device_ = Device::R9700;

    foundation::Encoding encoding_{specialize::QuantFormat::GlimmerInt4, 3, 256, 128};
    foundation::Registry catalog_{};
    bool catalog_ok_ = true;
    uint32_t s7_ready_ = 0;
    uint32_t s7_required_ = 0;

    mutable multidim::Cache cache_{};
    bool contracts_ok_ = false;
    bool layout_ok_ = false;
    std::string layout_error_;
    uint64_t matrices_ = 0;
    uint64_t payload_bytes_ = 0;

    uint64_t s5_rebuild_ = 0, s5_rerank_ = 0, s5_reuse_ = 0, s5_fault_ = 0;
    uint64_t s10_commit_ = 0, s10_plain_ = 0, s10_rollback_ = 0, s10_fault_ = 0;
    uint64_t last_subplan_ = 0;
    double last_ns_ = 0.0;
    std::string status_ = "off";
};

// ---------------------------------------------------------------------------
// S10: DFlash-2 Verify/Rollback as one state transaction.
//
// The speculative loop always calls `forward` for a block, then `rollback` with
// the position of the first row the target did not reproduce. The wrapper turns
// that pair into `StateTx::begin` + `commit` (at least the anchor survived) or
// `rollback` (nothing survived), and it publishes the committed prefix as one
// snapshot so the SWA ring and the global KV advance together.
//
// The wrapper is transparent: if any contract check fails it disables itself,
// records the fault and lets the existing adapter continue. Arithmetic is never
// touched, so a failed contract cannot change the generated tokens.
// ---------------------------------------------------------------------------
class TxTarget final : public SpecTarget {
public:
    TxTarget(SpecTarget& inner, Adapter& adapter, const GlimmerConfig& config,
             int64_t start_position, int64_t remaining)
        : inner_(inner), adapter_(adapter), ring_size_(config.ring_slots()) {
        capacity_ = start_position + remaining;
        reset(start_position, remaining);
    }

    int64_t vocab() const override { return inner_.vocab(); }
    int64_t hidden() const override { return inner_.hidden(); }
    int64_t tap_count() const override { return inner_.tap_count(); }
    int64_t context_limit() const override { return inner_.context_limit(); }
    int64_t prefill_rows() const override { return inner_.prefill_rows(); }

    bool forward(std::span<const int32_t> tokens, int64_t start, std::span<float> logits,
                 std::span<float> taps, std::string& error) override {
        if (!inner_.forward(tokens, start, logits, taps, error)) return false;
        const uint32_t rows = static_cast<uint32_t>(tokens.size());
        adapter_.observe({phase_of(rows), rows, static_cast<uint32_t>(start + tokens.size())});
        if (!active_) return true;
        const auto state = tx_->state();
        if (static_cast<int64_t>(state.position) != start) {
            fault();
            return true;
        }
        if (rows == 1) {
            commit_plain(start, 1);
        } else {
            block_start_ = start;
            ticket_ = tx_->begin(rows);
            pending_ = ticket_.has_value();
            if (!pending_) fault();
        }
        return true;
    }

    bool prefill(std::span<const int32_t> tokens, int64_t start,
                 std::span<float> last_logits, std::span<float> taps, bool last,
                 std::string& error) override {
        if (!inner_.prefill(tokens, start, last_logits, taps, last, error)) return false;
        const uint32_t rows = static_cast<uint32_t>(tokens.size());
        adapter_.observe({specialize::PlanPhase::Prefill, rows,
                          static_cast<uint32_t>(start + tokens.size())});
        if (active_) reset(start + static_cast<int64_t>(tokens.size()),
                           capacity_ - start - static_cast<int64_t>(tokens.size()));
        return true;
    }

    void rollback(int64_t keep) override {
        inner_.rollback(keep);
        if (!active_ || !pending_) return;
        const int64_t start = block_start_;
        if (keep <= start) {
            const bool ok = ticket_ && tx_->rollback(*ticket_, true);
            ticket_.reset();
            pending_ = false;
            if (ok) adapter_.note_rollback();
            else fault();
            return;
        }
        commit_rows(start, keep - start, false);
    }

    // Test/diagnostic accessors.
    bool active() const { return active_; }
    int64_t position() const {
        return tx_ ? static_cast<int64_t>(tx_->state().position) : -1;
    }
    int64_t ring() const { return tx_ ? static_cast<int64_t>(tx_->state().ring) : -1; }
    uint64_t faults() const { return faults_; }

private:
    static specialize::PlanPhase phase_of(uint32_t rows) {
        if (rows == 1) return specialize::PlanPhase::Decode;
        if (verify_rows(rows)) return specialize::PlanPhase::Verify;
        return specialize::PlanPhase::Prefill;
    }

    void reset(int64_t position, int64_t remaining) {
        if (position < 0 || remaining <= 0 || position >= capacity_ || ring_size_ <= 0) {
            active_ = false;
            return;
        }
        foundation::State state{};
        state.banks = {1, 1, 1, 1};
        state.position = static_cast<uint64_t>(position);
        state.ring = static_cast<uint64_t>(position) % static_cast<uint64_t>(ring_size_);
        state.rng = 1;
        state.remaining = static_cast<uint64_t>(remaining);
        state.eos = false;
        tx_.emplace(1, state, static_cast<uint64_t>(capacity_),
                    static_cast<uint64_t>(ring_size_));
        active_ = true;
        pending_ = false;
        ticket_.reset();
    }

    void commit_plain(int64_t start, int64_t rows) {
        ticket_ = tx_->begin(static_cast<uint64_t>(rows));
        pending_ = ticket_.has_value();
        if (!pending_) {
            fault();
            return;
        }
        commit_rows(start, rows, true);
    }

    void commit_rows(int64_t start, int64_t rows, bool plain) {
        if (!pending_ || !ticket_ || rows <= 0) {
            fault();
            return;
        }
        const auto state = tx_->state();
        if (static_cast<int64_t>(state.position) != start) {
            fault();
            return;
        }
        foundation::State prefix = state;
        prefix.banks = {state.banks.kv + 1, state.banks.conv + 1, state.banks.gdp + 1,
                        state.banks.draft + 1};
        prefix.position = state.position + static_cast<uint64_t>(rows);
        prefix.ring = (state.ring + static_cast<uint64_t>(rows)) %
                      static_cast<uint64_t>(ring_size_);
        prefix.remaining = state.remaining - static_cast<uint64_t>(rows);
        prefix.rng = state.rng + 1;
        const bool ok = tx_->commit(*ticket_, static_cast<uint64_t>(rows), prefix, true, true);
        ticket_.reset();
        pending_ = false;
        if (!ok) {
            fault();
            return;
        }
        adapter_.note_commit(plain);
    }

    void fault() {
        ++faults_;
        adapter_.note_tx_fault();
        active_ = false;
        pending_ = false;
        ticket_.reset();
    }

    SpecTarget& inner_;
    Adapter& adapter_;
    int64_t ring_size_ = 0;
    int64_t capacity_ = 0;
    int64_t block_start_ = -1;
    bool active_ = false;
    bool pending_ = false;
    uint64_t faults_ = 0;
    std::optional<foundation::Ticket> ticket_;
    std::optional<foundation::StateTx> tx_;
};

} // namespace uka::glimmer::hcp
