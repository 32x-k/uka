#pragma once

#include "uka/glimmer_drafter.hpp"
#include "uka/glimmer_graph.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

// Strict-lossless greedy speculative decoding for the Muse Glimmer 1.5 30B
// target and its official DFlash-2 block drafter.
//
// The guarantee is the same one llama.cpp's speculative path documents: for
// `temperature == 0` the emitted sequence is *exactly* the target's own greedy
// sequence, whatever the drafter proposes. A rejected draft is discarded before
// it can influence the next step; an accepted draft is only accepted because the
// target itself produced the same token at the same position.
//
// The loop is written against two adapters so the identical code runs on the
// CPU oracle (tests) and on the HIP executor (runner). Both adapters must
// expose the target's residual taps at the drafter's five tap layers, using the
// HF output-layer convention (`dflash_config.target_layer_ids`).
namespace uka::glimmer {

struct SpeculativeStats {
    double decode_seconds = 0.0;
    int64_t rounds = 0;          // verify rounds (including plain steps)
    int64_t drafted = 0;         // tokens the drafter proposed
    int64_t accepted = 0;        // proposals the target confirmed
    int64_t plain_steps = 0;     // rounds that decoded a single token
    int64_t target_forwards = 0; // target calls
    // Adaptive-width telemetry. Fixed-width runs leave these at zero except for
    // `final_width`, which is the width the caller requested.
    int64_t final_width = 0;
    int64_t width_switches = 0;
    int64_t probes = 0;
    int64_t rounds_width_0 = 0;
    int64_t rounds_width_3 = 0;
    int64_t rounds_width_7 = 0;
    int64_t rounds_width_15 = 0;
};

// Picks a draft width from {0, 3, 7, 15} from the acceptance length and the
// measured round cost. It is deliberately a small online policy rather than a
// hard-coded language switch: the same object works for the CPU oracle and the
// HIP loop, and every decision is observable in SpeculativeStats.
class AdaptiveDraftWidth {
public:
    struct Options {
        double ema_alpha = 0.5;
        // Emitted tokens between low-cost probes after the policy falls to 0.
        int64_t probe_interval = 64;
        // A probe must beat plain decoding by this factor to be adopted.
        double switch_margin = 1.10;
        // One-sample thresholds used only to order the short exploration.
        double high_accept = 2.0;
        double jump_accept = 2.5;
        double low_accept = 0.9;
        // A 15-wide block that already confirms this many tokens per round is
        // preferred even when a single early round's cost is noisy.
        double prefer15_accept = 4.0;
        // Below this acceptance a speculative width is compared with a measured
        // plain round before it is adopted.
        double plain_measure_below = 1.0;
    };

    AdaptiveDraftWidth();
    explicit AdaptiveDraftWidth(Options options);

    // Width to use for the next round. Always one of 0, 3, 7, 15.
    int64_t next_width();
    // Record the outcome of the round returned by next_width(). `seconds` is
    // the whole round (draft + target verify + rollback + drafter append).
    void observe(int64_t width, int64_t accepted, double seconds);

    int64_t current_width() const { return current_; }
    int64_t switches() const { return switches_; }
    int64_t probes() const { return probes_; }
    bool explored() const { return explored_; }
    // True when the target should keep producing tap rows: a speculative round
    // needs them, and a plain fallback needs them only if it may probe later.
    bool wants_taps() const { return current_ > 0 || probes_enabled_; }
    bool measured(int64_t width) const;
    double score(int64_t width) const;

private:
    struct State {
        int64_t samples = 0;
        double accepted = 0.0;
        double cost = 0.0;
    };

    static int slot(int64_t width);
    void record(int64_t width, int64_t accepted, double seconds);
    void decide();
    int best_width(bool include_plain) const;
    void switch_to(int64_t width);

    Options opt_;
    std::array<State, 4> state_{};
    int64_t current_ = 3;
    int64_t explore_ = 3;
    int64_t emitted_since_probe_ = 0;
    int64_t switches_ = 0;
    int64_t probes_ = 0;
    bool explored_ = false;
    bool measure_plain_ = false;
    bool probing_ = false;
    bool probes_enabled_ = false;
};

struct SpeculativeResult {
    std::vector<int32_t> tokens; // generated tokens only (prompt excluded)
    SpeculativeStats stats;
    bool stopped_on_eos = false;
};

// Target adapter. `forward` runs the target on `tokens` at absolute `start`
// (tokens[0] is at position `start`), writes `tokens.size() * vocab()` logits
// and, when `taps` is non-empty, `tokens.size() * tap_count() * hidden()` raw
// residual rows in [token][tap][hidden] order.
class SpecTarget {
public:
    virtual ~SpecTarget() = default;
    virtual int64_t vocab() const = 0;
    virtual int64_t hidden() const = 0;
    virtual int64_t tap_count() const = 0;
    // Exclusive upper bound on a position the target can accept.
    virtual int64_t context_limit() const = 0;
    virtual bool forward(std::span<const int32_t> tokens, int64_t start,
                         std::span<float> logits, std::span<float> taps,
                         std::string& error) = 0;
    // Optional device reduction. The same loop verifies the returned IDs.
    virtual bool has_greedy_verify() const { return false; }
    virtual bool verify_greedy(std::span<const int32_t>, int64_t, std::span<int32_t>,
                               std::span<float>, std::string& error) {
        error = "target cannot verify to ids";
        return false;
    }
    // Preferred prompt-chunk size. The speculative loop feeds the prompt in
    // these chunks so a 262K prompt never needs a prompt_count * vocab logits
    // buffer. 1 means "use the default whole-buffer fallback".
    virtual int64_t prefill_rows() const { return 1; }
    // Prompt prefill for one chunk. `last_logits` is sized vocab() for the final
    // chunk and empty otherwise; `taps` is sized tokens.size()*tap_count()*hidden()
    // when taps are wanted. The default implementation routes through forward().
    virtual bool prefill(std::span<const int32_t> tokens, int64_t start,
                         std::span<float> last_logits, std::span<float> taps, bool last,
                         std::string& error);
    // Discards every cache entry at a position >= `keep`. Entries below `keep`
    // must be untouched, so the accepted prefix stays exactly as verified.
    virtual void rollback(int64_t keep) = 0;
};

// Block-drafter adapter. `append` consumes target taps, `propose` returns `n`
// tokens for the block [anchor, mask * n] at absolute `position`.
class SpecDrafter {
public:
    virtual ~SpecDrafter() = default;
    virtual int64_t block_size() const = 0;
    // Start a prompt at position zero. A local drafter can ask for
    // history from a later absolute row. The target still sees all tokens.
    virtual int64_t begin_prefill(int64_t /*tokens*/) { return 0; }
    virtual bool append(std::span<const float> taps, int64_t first, std::string& error) = 0;
    virtual bool propose(int32_t anchor, int64_t position, int64_t n,
                         std::span<int32_t> out, std::string& error) = 0;
    virtual void truncate(int64_t length) = 0;
};

// Use the same prompt chunks, absolute history positions and final
// logits for both the host and device-controlled greedy loops.
bool prefill_speculative_prompt(SpecTarget& target, SpecDrafter& drafter, std::span<const int32_t> prompt,
                    std::vector<float>& last_logits, SpeculativeStats& stats, std::string& error);

// Runs the prompt through the target, then decodes until `max_new` tokens were
// produced or a token in `eos` was emitted. `draft_width` 0 means a plain greedy
// loop (still routed through both adapters so the reference and the
// speculative run share every code path). Returns false on any adapter error.
bool speculative_greedy(SpecTarget& target, SpecDrafter& drafter,
                        std::span<const int32_t> prompt, int64_t max_new,
                        int64_t draft_width, std::span<const int32_t> eos,
                        SpeculativeResult& out, std::string& error,
                        const std::function<void(int32_t)>& on_token = {});

// Same loop with the width chosen online by `policy`. The emitted sequence is
// identical to the plain greedy reference for every width transition; only the
// number of target forwards changes.
bool speculative_greedy_adaptive(SpecTarget& target, SpecDrafter& drafter,
                                 std::span<const int32_t> prompt, int64_t max_new,
                                 AdaptiveDraftWidth& policy, std::span<const int32_t> eos,
                                 SpeculativeResult& out, std::string& error,
                                 const std::function<void(int32_t)>& on_token = {});

// ---------------------------------------------------------------------------
// CPU adapters
// ---------------------------------------------------------------------------
// Wraps glimmer_forward_cpu_taps. Every forward snapshots the whole hybrid KV
// cache first, so rollback() restores the pre-round state byte for byte (the
// strict oracle; the device path only needs to restore the rejected suffix).
class CpuSpecTarget final : public SpecTarget {
public:
    // `suffix_rollback` mirrors the device path: rollback() restores only the
    // positions the rejected suffix touched, leaving everything below `keep`
    // untouched. With it off, the whole pre-round snapshot is restored (the
    // byte-exact oracle the tests compare against).
    CpuSpecTarget(const GlimmerWeights& weights, GlimmerKvCache& cache,
                  std::span<const int64_t> tap_layers, bool suffix_rollback = true);
    void set_suffix_rollback(bool on) { suffix_rollback_ = on; }

    int64_t vocab() const override;
    int64_t hidden() const override;
    int64_t tap_count() const override;
    int64_t context_limit() const override;
    bool forward(std::span<const int32_t> tokens, int64_t start,
                 std::span<float> logits, std::span<float> taps,
                 std::string& error) override;
    int64_t prefill_rows() const override { return 64; }
    void rollback(int64_t keep) override;

private:
    const GlimmerWeights& weights_;
    GlimmerKvCache& cache_;
    bool run(std::span<const int32_t> tokens, int64_t start, std::span<float> logits,
             std::span<float> taps, std::string& error);
    std::vector<int64_t> tap_layers_;
    std::vector<int32_t> last_tokens_;
    GlimmerKvCache snapshot_;
    int64_t snapshot_start_ = 0;
    int64_t snapshot_count_ = 0;
    bool suffix_rollback_ = true;
};

class CpuSpecDrafter final : public SpecDrafter {
public:
    CpuSpecDrafter(const DrafterWeights& weights, DrafterKvCache& cache,
                   const GlimmerWeights& target);

    int64_t block_size() const override;
    bool append(std::span<const float> taps, int64_t first, std::string& error) override;
    bool propose(int32_t anchor, int64_t position, int64_t n, std::span<int32_t> out,
                 std::string& error) override;
    void truncate(int64_t length) override;

private:
    const DrafterWeights& weights_;
    DrafterKvCache& cache_;
    const GlimmerWeights& target_;
};

} // namespace uka::glimmer
