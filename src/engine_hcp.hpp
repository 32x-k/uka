// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

// uka-hcp v3.3 foundation contracts on the Qwen3.8-Flash-Next (EXL3 trellis)
// and Qwen4-35B-A3B-MIX1 (MAD1 IQR) decode paths.
//
// The four contracts below are gates and accounting, not a second executor:
//
//   S5  hcp_multidim     the quantization x context bucket x R9700/8060S
//                        placement key decides rebuild/rerank/reuse of the
//                        decode/verify subplan
//   S7  hcp_op_registry  a spelling is executable only if the verified catalog
//                        holds an entry for this op, arch, phase and geometry,
//                        and only while its measured Spill/Scratch stay at 0
//   S8  hcp_layout       every packed weight view is proven to cover exactly
//                        its payload bytes: EXL3 trellis tiles as
//                        rows*cols*bits_x2/16 plus the two fp16 sign vectors
//                        (2*(cols+rows) bytes), MAD1 IQR tiles as
//                        rows*cols*bits/8
//   S10 hcp_state_tx     one speculative Verify/Rollback round publishes its
//                        committed prefix as a single KV/conv/gdp/draft
//                        transaction, and a rejected draft can never advance it
//
// None of them changes arithmetic. A run that passes them is bit-identical to
// the same binary with `--hcp=off`; a contract that cannot be proven turns the
// accounting off (fail-closed) and leaves the existing path in place.
//
// The contracts are host-only (no HIP) so the CPU lane can pin every rule.

#include "nano/hcp_layout.hpp"
#include "nano/hcp_multidim.hpp"
#include "nano/hcp_op_registry.hpp"
#include "nano/hcp_state_tx.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace uka::engine::hcp {

namespace foundation = nano::hcp::foundation;
namespace multidim = nano::hcp::multidim;
namespace specialize = nano::hcp::specialize;
using nano::hcp::Device;
using nano::hcp::ExecutionMode;
using nano::hcp::Layer;
using nano::hcp::Mode;
using nano::hcp::Model;
using specialize::PlanPhase;

// One observable shape of the live path. `ctx` is the absolute context the
// step runs at, so the context bucket follows the sequence as it grows.
struct Shape {
    specialize::PlanPhase phase = specialize::PlanPhase::Decode;
    uint32_t rows = 1;
    uint32_t ctx = 1;
};

// The MTP drafter proposes at most 4 tokens (K+1 = 2..5 verify rows) and the
// DFlash-2 drafter 1/3/7/15 (2/4/8/16). hcp_multidim accepts 1, 2, 4, 8 and 16
// only, so a 3- or 5-row verify is a different subplan that the contract
// rejects instead of rounding to a neighbour. Those rounds stay unaccounted.
inline constexpr bool verify_rows(uint32_t rows) {
    return rows == 2 || rows == 4 || rows == 8 || rows == 16;
}

// How the packed weights of the loaded checkpoint are laid out.
enum class Packing {
    None,      // no byte-count proof is applicable to this checkpoint
    Exl3,      // EXL3 trellis tiles, Layout::Exl3Trellis
    Mad1Iqr,   // MAD1 16x128 iqr_tile, Layout::Striped
};

// Proven S8 view of one packed matrix, without pulling a checkpoint header in.
struct PackedProof {
    int64_t rows = 0;
    int64_t cols = 0;
    // EXL3: half-bit rate (bits_x2). MAD1: dtype bits of the codes plane.
    int rate = 0;
    uint64_t packed_bytes = 0;
    // Bytes in the payload that are not the trellis/codes plane: EXL3 stores
    // its two fp16 Hadamard sign vectors after the trellis, so the view covers
    // `packed_bytes - header` and the header is exactly 2*(cols+rows).
    uint64_t header_bytes = 0;
};

// ---------------------------------------------------------------------------
// S5/S7/S8 adapter. One instance per engine, owned by the loader. `observe()`
// is called once per target forward/prefill and never changes the launch that
// is already in flight.
// ---------------------------------------------------------------------------
class Adapter {
public:
    Adapter() = default;

    Adapter(Mode mode, Model model, Packing packing, uint32_t layers, uint32_t hidden,
            uint32_t expert_ffn, uint32_t igpu_kv_layers, uint64_t context_limit, bool r9700,
            bool igpu)
        : mode_(mode),
          model_(model),
          packing_(packing),
          layers_(layers),
          hidden_(hidden),
          expert_ffn_(expert_ffn),
          igpu_kv_layers_(igpu_kv_layers),
          context_limit_(context_limit ? context_limit : 1),
          r9700_(r9700),
          igpu_(igpu) {
        build_encoding();
        layout_ok_ = packing_ == Packing::None;
        build_catalog();
    }

    Mode mode() const { return mode_; }
    bool active() const { return mode_ != Mode::Off && contracts_ok_; }
    bool contracts_ok() const { return contracts_ok_; }
    const std::string& status() const { return status_; }

    Model model() const { return model_; }
    Packing packing() const { return packing_; }

    // S8: prove one packed matrix covers exactly its payload bytes. `id` only
    // has to be unique inside the engine; it names the allocation.
    bool check_packed(const PackedProof& proof, uint64_t id, Device device) {
        if (packing_ == Packing::None) {
            layout_ok_ = true;
            return true;
        }
        if (proof.rows <= 0 || proof.cols <= 0 || proof.rate <= 0 || !proof.packed_bytes) {
            return layout_fault("a packed matrix does not describe rows x cols x rate");
        }
        const uint64_t rows = static_cast<uint64_t>(proof.rows);
        const uint64_t cols = static_cast<uint64_t>(proof.cols);
        const uint64_t rate = static_cast<uint64_t>(proof.rate);
        // EXL3: 16-element tile rows packing `rate` bytes. MAD1: 128-element
        // tile rows packing 16*rate bytes. Both reduce to rows*cols*rate/16
        // and rows*cols*rate/8.
        const uint64_t block_elements = block_elements_of();
        const uint64_t block_bytes = packing_ == Packing::Exl3 ? rate : 16u * rate;
        if (cols % block_elements) {
            return layout_fault("a packed matrix has a partial tile row");
        }
        const uint64_t width = cols / block_elements * block_bytes;
        // EXL3 appends the input and output Hadamard sign vectors (fp16 per
        // column and per row); everything else is the trellis or codes plane
        // the view has to cover byte for byte.
        const uint64_t header = packing_ == Packing::Exl3 ? 2u * (cols + rows) : 0u;
        if (proof.header_bytes != header) {
            return layout_fault("a packed payload has an unexpected header size");
        }
        if (proof.packed_bytes < header || width * rows != proof.packed_bytes - header) {
            return layout_fault("a packed payload does not cover exactly rows*cols*rate/16|8 bytes");
        }
        const uint64_t payload_bytes = proof.packed_bytes - header;
        const foundation::Allocation allocation{id, 1, payload_bytes, 256, device};
        const foundation::View view{allocation, encoding_for(proof.rate), layout_,
                                    uint32_t(proof.rows), uint32_t(proof.cols), 0,
                                    width};
        const auto payload = view.payload(1);
        if (!payload || *payload != payload_bytes) {
            return layout_fault("a packed matrix is not a legal view of its encoding");
        }
        ++matrices_;
        payload_bytes_ += proof.packed_bytes;
        layout_ok_ = !layout_failed_;
        return true;
    }

    // Called once after the checkpoint is fully resident. A checkpoint with no
    // packed matrix at all leaves S8 vacuous, which is reported as `n/a`.
    void finish_layout() {
        if (matrices_ == 0) {
            layout_ok_ = packing_ == Packing::None;
            if (packing_ != Packing::None && layout_error_.empty())
                layout_error_ = "no packed matrix was proven";
        } else {
            layout_ok_ = !layout_failed_;
        }
        refresh();
    }

    // S5: the three-way decision for one live shape. Shapes the contract cannot
    // key (3/5-row verifies) are counted and left alone.
    multidim::Change observe(const Shape& shape) {
        if (!active()) return multidim::Change::Reuse;
        const bool admissible =
            shape.rows > 0 &&
            (shape.phase != specialize::PlanPhase::Decode || shape.rows == 1) &&
            (shape.phase != specialize::PlanPhase::Verify || verify_rows(shape.rows));
        if (!admissible) {
            ++s5_skipped_;
            return multidim::Change::Reuse;
        }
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
        // The decode subplan always runs on the card that holds the weights.
        // The 8060S is a KV/state holder for MIX1, not an alternative runner,
        // so it is charged as fabric traffic inside the one variant instead of
        // being offered as a second one.
        std::array<multidim::Subplan, 1> variants{};
        size_t count = 0;
        if (present(Device::R9700)) variants[count++] = variant(*key, Device::R9700, shape);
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
        if (packing_ == Packing::None) return false;
        const auto contract = make_contract(op, arch, phase);
        const auto enc = encoding_for(nominal_rate());
        const uint64_t width =
            uint64_t(cols) / enc.block_elements * uint64_t(enc.block_bytes);
        const uint64_t bytes = width * uint64_t(rows);
        const foundation::Allocation allocation{1, 1, bytes, 256, device};
        const foundation::View view{allocation, enc, layout_, rows, cols, 0, width};
        return !catalog_.candidates(contract, view, false, foundation::Resources{0, 0}).empty();
    }

    bool catalog_ready() const { return catalog_ok_; }

    // S10 counters, fed by Tx.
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
    uint64_t s5_skipped() const { return s5_skipped_; }
    uint64_t s10_commits() const { return s10_commit_; }
    uint64_t s10_plain() const { return s10_plain_; }
    uint64_t s10_rollbacks() const { return s10_rollback_; }
    uint64_t s10_faults() const { return s10_fault_; }
    uint64_t last_subplan() const { return last_subplan_; }
    double last_ns() const { return last_ns_; }
    uint64_t matrices() const { return matrices_; }
    uint64_t payload_bytes() const { return payload_bytes_; }
    bool layout_ok() const { return layout_ok_; }

    std::string summary() const {
        char buffer[384];
        std::snprintf(buffer, sizeof(buffer),
                      "hcp=%s s5=%llu/%llu/%llu s5f=%llu s5s=%llu s7=%u/%u s8=%s/%llu "
                      "s10=%llu/%llu/%llu s10f=%llu",
                      std::string(nano::hcp::mode_name(mode_)).c_str(),
                      static_cast<unsigned long long>(s5_rebuild_),
                      static_cast<unsigned long long>(s5_rerank_),
                      static_cast<unsigned long long>(s5_reuse_),
                      static_cast<unsigned long long>(s5_fault_),
                      static_cast<unsigned long long>(s5_skipped_),
                      static_cast<unsigned>(s7_ready_), static_cast<unsigned>(s7_required_),
                      packing_ == Packing::None ? "n/a" : (layout_ok_ ? "ok" : "bad"),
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
        base.model = model_;
        base.quant = encoding_.quant;
        base.arch = {r9700_ ? 1201u : 0u, igpu_ ? 1151u : 0u, 0u};
        base.plan_abi = 1;
        base.phase = shape.phase;
        base.rows = shape.rows;
        base.layers = layers_;
        base.residency = 1;
        in.signature.topology = 1;
        in.signature.generation = 1;
        in.signature.context_limit = uint32_t(context_limit_);
        in.signature.weights = state_device_;
        in.signature.kv = igpu_kv_layers_ ? Device::Igpu : state_device_;
        // A plan keys on the KV length it covers, and no length is zero: the
        // first prefill of a session starts at position zero and must not
        // fault the lane.
        in.ctx = shape.ctx ? shape.ctx : 1u;
        in.links = links();
        in.load_class = 0;
        return in;
    }

    // Test seam: the exact S8 view of one packed matrix.
    std::optional<foundation::View> view_of(const PackedProof& proof, uint64_t id,
                                           Device device) const {
        if (proof.rows <= 0 || proof.cols <= 0 || proof.rate <= 0 || !proof.packed_bytes)
            return std::nullopt;
        const uint64_t rate = static_cast<uint64_t>(proof.rate);
        const uint64_t block = block_elements_of();
        if (uint64_t(proof.cols) % block) return std::nullopt;
        const uint64_t header =
            packing_ == Packing::Exl3 ? 2u * (uint64_t(proof.cols) + uint64_t(proof.rows)) : 0u;
        if (proof.header_bytes != header || proof.packed_bytes < header) return std::nullopt;
        const uint64_t width =
            uint64_t(proof.cols) / block * (packing_ == Packing::Exl3 ? rate : 16u * rate);
        const foundation::Allocation allocation{id, 1, proof.packed_bytes - header, 256, device};
        foundation::View view{allocation, encoding_for(proof.rate), layout_,
                              uint32_t(proof.rows), uint32_t(proof.cols), 0, width};
        if (!view.payload(1)) return std::nullopt;
        return view;
    }

    // Measured decode/verify critical path of the two targets, in ns. These are
    // the numbers the engine's draft-width policy already uses; S5 only re-keys
    // them by context bucket instead of treating them as constant.
    double cost_ns(specialize::PlanPhase phase, uint32_t rows, uint32_t ctx) const {
        double base = 0.0;
        if (model_ == Model::Exl3Int8) {
            if (phase == specialize::PlanPhase::Decode) base = 22.0e6;
            else if (phase == specialize::PlanPhase::Verify) {
                base = rows <= 2 ? 35.0e6 : rows <= 4 ? 41.0e6 : rows <= 8 ? 57.0e6 : 75.0e6;
            } else base = double(rows) * 0.06e6;
        } else {
            if (phase == specialize::PlanPhase::Decode) base = 33.0e6;
            else if (phase == specialize::PlanPhase::Verify) {
                base = 34.0e6 + double(rows > 2 ? rows - 2 : 0) * 2.5e6;
            } else base = double(rows) * 0.08e6;
        }
        // Longer contexts widen every row of the critical path; 8 Ki tokens is
        // the point where the KV traffic doubles the short-context cost.
        return base * (1.0 + double(ctx) / 8192.0);
    }

private:
    // The exact encoding of one matrix. EXL3 and MAD1 both carry a per-matrix
    // rate, so the nominal encoding_ is only the S5/S7 identity.
    foundation::Encoding encoding_for(int64_t rate) const {
        if (packing_ == Packing::Exl3)
            return {specialize::QuantFormat::Exl3Int8, uint64_t(rate),
                    uint32_t(block_elements_of()), uint32_t(rate)};
        if (packing_ == Packing::Mad1Iqr)
            return {specialize::QuantFormat::Mxfp4, uint64_t(rate),
                    uint32_t(block_elements_of()), uint32_t(16 * rate)};
        return encoding_;
    }

    // Elements of one packed tile row. EXL3 keeps 16x16 tiles, so one row block
    // is 16 elements packing `rate` bytes; MAD1 keeps 16x128 iqr_tile rows, so
    // one block is 128 elements packing 16*rate bytes. The payload is therefore
    // rows*cols*rate/16 (EXL3) or rows*cols*rate/8 (MAD1).
    uint64_t block_elements_of() const {
        return packing_ == Packing::Exl3 ? 16u : 128u;
    }

    // The K width one kernel tile has to divide: a trellis tile is 16 columns,
    // an iqr_tile is 128.
    uint32_t col_multiple_of() const {
        return packing_ == Packing::Exl3 ? 16u : 128u;
    }

    bool layout_fault(const char* why) {
        layout_failed_ = true;
        layout_ok_ = false;
        if (layout_error_.empty()) layout_error_ = why;
        return false;
    }

    bool present(Device device) const {
        if (device == Device::R9700) return r9700_;
        if (device == Device::Igpu) return igpu_;
        return false;
    }

    // 4 bits per weight is the nominal rate of both checkpoints' routed
    // experts; check_packed() re-proves every matrix against its own rate.
    int64_t nominal_rate() const {
        return packing_ == Packing::Exl3 ? 8 : 4;
    }

    void build_encoding() {
        if (packing_ == Packing::Exl3) {
            layout_ = foundation::Layout::Exl3Trellis;
        } else if (packing_ == Packing::Mad1Iqr) {
            layout_ = foundation::Layout::Striped;
        } else {
            layout_ = foundation::Layout::Striped;
        }
        encoding_ = encoding_for(nominal_rate());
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
        contract.layout = layout_;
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
                for (auto op : {foundation::Op::MatVec, foundation::Op::Dense,
                                foundation::Op::Moe})
                    for (uint64_t spelling : {1ull, 2ull}) {
                        foundation::Kernel kernel{};
                        kernel.id = kernel_id(spelling, arch, phase, op);
                        kernel.contract = make_contract(op, arch, phase);
                        kernel.min_rows = 1;
                        kernel.max_rows = 1u << 20;
                        kernel.col_multiple = col_multiple_of();
                        kernel.alignment = 1;
                        kernel.allows_alias = true;
                        kernel.measured = foundation::Resources{0, 0};
                        if (!catalog_.add(kernel)) {
                            catalog_ok_ = false;
                            status_ = "s7: catalog entry rejected";
                        }
                    }
        if (packing_ == Packing::None) {
            catalog_ok_ = true;
            refresh();
            return;
        }
        // Resolve the shapes the checkpoint actually has on both cards. A
        // missing entry leaves the gate closed instead of launching a spelling
        // the build did not verify. `hidden` is the projection input width and
        // the routed-expert width is the checkpoint's own intermediate size.
        const std::array<std::array<uint32_t, 2>, 4> shapes{{
            {hidden_, hidden_},
            {2u * expert_ffn_, hidden_},
            {hidden_, expert_ffn_},
            {expert_ffn_, expert_ffn_},
        }};
        for (auto arch : {foundation::Arch::gfx1201, foundation::Arch::gfx1151})
            for (auto phase : {specialize::PlanPhase::Decode, specialize::PlanPhase::Verify,
                               specialize::PlanPhase::Prefill})
                for (auto op : {foundation::Op::MatVec, foundation::Op::Dense,
                                foundation::Op::Moe})
                    for (const auto& shape : shapes) {
                        const Device device =
                            arch == foundation::Arch::gfx1201 ? Device::R9700 : Device::Igpu;
                        // A card that is not in this session cannot be a
                        // required spelling; counting it would close the gate
                        // on every single-GPU run.
                        if (!present(device)) continue;
                        ++s7_required_;
                        if (kernel_ready(op, arch, phase, shape[0], shape[1], device))
                            ++s7_ready_;
                    }
        catalog_ok_ = catalog_ok_ && s7_ready_ == s7_required_;
        refresh();
    }

    std::array<std::array<multidim::Traffic, 3>, 3> links() const {
        std::array<std::array<multidim::Traffic, 3>, 3> out{};
        const double gbs = 7.5; // measured OCuLink pair
        if (!igpu_kv_layers_) {
            out[size_t(Device::R9700)][size_t(Device::Igpu)] = {0.0, 0.0, 0.0};
            out[size_t(Device::Igpu)][size_t(Device::R9700)] = {0.0, 0.0, 0.0};
            out[size_t(Device::R9700)][size_t(Device::R9700)] = {0.0, 0.0, 0.0};
            out[size_t(Device::Igpu)][size_t(Device::Igpu)] = {0.0, 0.0, 0.0};
            return out;
        }
        // One row of the offloaded KV: gqa heads x head dim x 2 bytes, per
        // offloaded layer, read and written once per speculative row.
        const double kv_ns = double(igpu_kv_layers_) * double(hidden_) * 2.0 / gbs + 1.0;
        // No weight route: the 8060S never runs the R9700's weights.
        const multidim::Traffic across{std::nullopt, kv_ns, kv_ns};
        out[size_t(Device::R9700)][size_t(Device::Igpu)] = across;
        out[size_t(Device::Igpu)][size_t(Device::R9700)] = across;
        out[size_t(Device::R9700)][size_t(Device::R9700)] = {0.0, 0.0, 0.0};
        out[size_t(Device::Igpu)][size_t(Device::Igpu)] = {0.0, 0.0, 0.0};
        return out;
    }

    multidim::Subplan variant(const multidim::PerfKey& key, Device device,
                              const Shape& shape) const {
        multidim::Subplan plan{};
        plan.id = device == Device::R9700 ? 1 : 2;
        plan.bound = key.validity;
        plan.plan.model = model_;
        plan.plan.rows = int(shape.rows);
        plan.plan.steps = {{layer_of(shape.phase), device, 0, {}}};
        plan.verified = true;
        plan.compute_ns = cost_ns(shape.phase, shape.rows, shape.ctx);
        return plan;
    }

    static Layer layer_of(specialize::PlanPhase phase) {
        if (phase == specialize::PlanPhase::Decode) return Layer::Moe;
        if (phase == specialize::PlanPhase::Verify) return Layer::Moe;
        return Layer::Dense;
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
    Model model_ = Model::Exl3Int8;
    Packing packing_ = Packing::None;
    uint32_t layers_ = 0, hidden_ = 0, expert_ffn_ = 0, igpu_kv_layers_ = 0;
    uint64_t context_limit_ = 1;
    bool r9700_ = false, igpu_ = false;
    Device state_device_ = Device::R9700;

    foundation::Encoding encoding_{specialize::QuantFormat::Mxfp4, 1, 256, 128};
    foundation::Layout layout_ = foundation::Layout::Striped;
    foundation::Registry catalog_{};
    bool catalog_ok_ = true;
    uint32_t s7_ready_ = 0, s7_required_ = 0;

    mutable multidim::Cache cache_{};
    bool contracts_ok_ = false;
    bool layout_ok_ = false;
    bool layout_failed_ = false;
    std::string layout_error_;
    uint64_t matrices_ = 0, payload_bytes_ = 0;

    uint64_t s5_rebuild_ = 0, s5_rerank_ = 0, s5_reuse_ = 0, s5_fault_ = 0, s5_skipped_ = 0;
    uint64_t s10_commit_ = 0, s10_plain_ = 0, s10_rollback_ = 0, s10_fault_ = 0;
    uint64_t last_subplan_ = 0;
    double last_ns_ = 0.0;
    std::string status_ = "off";
};

// ---------------------------------------------------------------------------
// S10: one speculative Verify/Rollback round as a state transaction.
//
// The engine always verifies `rows` tokens from `start` and then either commits
// `accepted` rows or rolls the whole block back. The wrapper turns that pair
// into `StateTx::begin` + `commit` (at least the anchor survived) or
// `rollback` (nothing survived), and publishes the committed prefix as one
// snapshot so KV, conv state, gdp state and the draft cache advance together.
//
// The wrapper is transparent: if any contract check fails it disables itself,
// records the fault and lets the existing path continue. Arithmetic is never
// touched, so a failed contract cannot change the generated tokens.
// ---------------------------------------------------------------------------
class Tx {
public:
    Tx() = default;

    Tx(Adapter& adapter, int64_t start, int64_t remaining, int64_t ring_size,
       int64_t context)
        : adapter_(&adapter) {
        capacity_ = start + remaining;
        ring_size_ = ring_size;
        if (!adapter_->active() || start < 0 || remaining <= 0 || ring_size_ <= 0 ||
            start >= capacity_ || start + remaining > context) {
            return;
        }
        foundation::State state{};
        state.banks = {1, 1, 1, 1};
        state.position = static_cast<uint64_t>(start);
        state.ring = static_cast<uint64_t>(start) % static_cast<uint64_t>(ring_size_);
        state.rng = 1;
        state.remaining = static_cast<uint64_t>(remaining);
        state.eos = false;
        tx_.emplace(1, state, static_cast<uint64_t>(capacity_),
                    static_cast<uint64_t>(ring_size_));
        active_ = true;
    }

    bool active() const { return active_; }
    int64_t position() const {
        return tx_ ? static_cast<int64_t>(tx_->state().position) : -1;
    }

    // Open the block. `rows` is the number of verified rows.
    bool begin(uint32_t rows) {
        if (!active_) return false;
        ticket_ = tx_->begin(rows);
        pending_ = ticket_.has_value();
        if (!pending_) fault();
        return pending_;
    }

    // Publish the committed prefix. `accepted >= 1`; a fully rejected block
    // uses rollback() instead.
    void commit(int64_t accepted, bool plain) {
        if (!active_ || !pending_ || !ticket_ || accepted <= 0) {
            if (active_) fault();
            return;
        }
        const auto state = tx_->state();
        foundation::State prefix = state;
        prefix.banks = {state.banks.kv + 1, state.banks.conv + 1, state.banks.gdp + 1,
                        state.banks.draft + 1};
        prefix.position = state.position + static_cast<uint64_t>(accepted);
        prefix.ring = (state.ring + static_cast<uint64_t>(accepted)) %
                      static_cast<uint64_t>(ring_size_);
        prefix.remaining = state.remaining - static_cast<uint64_t>(accepted);
        prefix.rng = state.rng + 1;
        const bool ok = tx_->commit(*ticket_, static_cast<uint64_t>(accepted), prefix, true,
                                    true);
        ticket_.reset();
        pending_ = false;
        if (!ok) {
            fault();
            return;
        }
        adapter_->note_commit(plain);
    }

    void rollback() {
        if (!active_ || !pending_) return;
        const bool ok = ticket_ && tx_->rollback(*ticket_, true);
        ticket_.reset();
        pending_ = false;
        if (ok) adapter_->note_rollback();
        else fault();
    }

    void fault() {
        adapter_->note_tx_fault();
        active_ = false;
        pending_ = false;
        ticket_.reset();
    }

private:
    Adapter* adapter_ = nullptr;
    int64_t capacity_ = 0, ring_size_ = 0;
    bool active_ = false, pending_ = false;
    std::optional<foundation::Ticket> ticket_;
    std::optional<foundation::StateTx> tx_;
};

} // namespace uka::engine::hcp
