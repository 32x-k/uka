#pragma once

#include "uka/glimmer_drafter_gpu.hpp"
#include "uka/glimmer_gpu.hpp"
#include "uka/glimmer_speculative.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

// HIP adapters for `speculative_greedy`: the target is the Glimmer 1.5 30B
// executor, the drafter is the official DFlash-2 block drafter. The loop is the
// same code the CPU tests exercise, so the strict-lossless argument does not
// depend on which adapter is plugged in.
namespace uka::glimmer::gpu {

// Target adapter. Every forward stages the rows it writes so that a rejected
// draft can be undone with `rollback_verify`; `rollback` therefore only has to
// rewind the staged block. A rollback failure is sticky: the next `forward`
// reports it, so the loop can never continue on a corrupt cache.
class GpuSpecTarget final : public SpecTarget {
public:
    GpuSpecTarget(Model& model, Cache& cache, const GlimmerConfig& config,
                  std::span<const int64_t> tap_layers, int64_t prefill_chunk = 0);

    int64_t vocab() const override;
    int64_t hidden() const override;
    int64_t tap_count() const override;
    int64_t context_limit() const override;
    bool forward(std::span<const int32_t> tokens, int64_t start, std::span<float> logits,
                 std::span<float> taps, std::string& error) override;
    bool has_greedy_verify() const override;
    bool verify_greedy(std::span<const int32_t> tokens, int64_t start, std::span<int32_t> ids,
                       std::span<float> taps, std::string& error) override;
    int64_t prefill_rows() const override;
    bool prefill(std::span<const int32_t> tokens, int64_t start,
                 std::span<float> last_logits, std::span<float> taps, bool last,
                 std::string& error) override;
    void rollback(int64_t keep) override;

private:
    Model& model_;
    Cache& cache_;
    GlimmerConfig config_;
    int64_t prefill_rows_;
    std::vector<int64_t> tap_layers_;
    std::string sticky_error_;
};

// Drafter adapter. `append` continues at the drafter's cache length and
// `propose` borrows the target's raw embedding/head, exactly like the reference.
class GpuSpecDrafter final : public SpecDrafter {
public:
    GpuSpecDrafter(Drafter& drafter, DrafterCache& cache, const Model& target,
                   const DrafterConfig& config);

    int64_t block_size() const override;
    int64_t begin_prefill(int64_t tokens) override;
    bool append(std::span<const float> taps, int64_t first, std::string& error) override;
    bool propose(int32_t anchor, int64_t position, int64_t n, std::span<int32_t> out,
                 std::string& error) override;
    void truncate(int64_t length) override;

private:
    Drafter& drafter_;
    DrafterCache& cache_;
    const Model& target_;
    DrafterConfig config_;
};

} // namespace uka::glimmer::gpu
