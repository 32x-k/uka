// Strict-lossless tests for DFlash-2 speculative decoding (P4).
//
// The contract under test: for greedy decoding the emitted sequence is exactly
// the target's own greedy sequence, whatever the drafter proposes. Each scenario
// compares a speculative run against the same loop with drafting disabled, which
// is itself the target's plain greedy decode.
//
// Scenarios: every fixed draft width, a drafter that always agrees (full
// accept), one that never agrees (forced reject), one that agrees only on the
// first proposal, a random drafter, EOS termination, the sliding-window ring
// wrap, and the rollback of both cache families (BF16 ring and global INT4).

#include "uka/glimmer_speculative.hpp"
#include "glimmer_feedback_cases.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace uka::glimmer;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++g_failures;
    }
}

constexpr uint64_t kSeed = 0x51ec;

// The mini drafter normally uses a 4-row block; widen it so the 1/3/7/15 draft
// widths are all distinct.
DrafterConfig wide_drafter_config() {
    DrafterConfig config = synthetic_drafter_config();
    config.block_size = 16;
    config.mask_token_id = config.vocab - 1;
    return config;
}

struct Model {
    GlimmerConfig target_config;
    GlimmerWeights target;
    DrafterConfig drafter_config;
    DrafterWeights drafter;
    std::vector<int64_t> taps;
};

Model make_model() {
    Model model;
    model.target_config = synthetic_glimmer_config();
    model.target_config.layers = 6; // taps at layer outputs 1..5
    model.target = make_synthetic_glimmer_weights(model.target_config, kSeed);
    model.drafter_config = wide_drafter_config();
    model.drafter = make_synthetic_drafter_weights(model.drafter_config, kSeed ^ 0x9e37);
    model.taps = {1, 2, 3, 4, 5};
    return model;
}

std::vector<int32_t> make_prompt(int64_t count) {
    std::vector<int32_t> prompt(static_cast<size_t>(count));
    uint32_t state = 0x1234u;
    for (int64_t i = 0; i < count; ++i) {
        state = state * 1664525u + 1013904223u;
        prompt[static_cast<size_t>(i)] = static_cast<int32_t>((state >> 16) % 512u);
    }
    return prompt;
}

// A drafter whose proposals are scripted. The target still decides what is
// accepted, so a wrong script can only cost throughput, never correctness.
class ScriptedDrafter final : public SpecDrafter {
public:
    enum class Mode { kAgree, kReject, kFirstOnly, kRandom };

    ScriptedDrafter(int64_t block_size, Mode mode, int64_t prompt_count,
                    std::vector<int32_t> continuation, int64_t vocab)
        : block_size_(block_size),
          mode_(mode),
          prompt_count_(prompt_count),
          continuation_(std::move(continuation)),
          vocab_(vocab) {}

    int64_t block_size() const override { return block_size_; }

    bool append(std::span<const float> taps, int64_t first, std::string& error) override {
        (void)taps;
        (void)first;
        error.clear();
        return true;
    }

    bool propose(int32_t anchor, int64_t position, int64_t n, std::span<int32_t> out,
                 std::string& error) override {
        (void)anchor;
        error.clear();
        for (int64_t i = 0; i < n; ++i) {
            const int64_t at = position + 1 + i - prompt_count_;
            int32_t token = 0;
            switch (mode_) {
            case Mode::kAgree:
                token = reference(at);
                break;
            case Mode::kReject:
                // Exactly one above the target's own continuation, so the
                // proposal can never match the target's greedy prediction.
                token = (reference(at) + 1) % static_cast<int32_t>(vocab_);
                break;
            case Mode::kFirstOnly:
                token = i == 0 ? reference(at) : (reference(at) + 1) % static_cast<int32_t>(vocab_);
                break;
            case Mode::kRandom:
                state_ = state_ * 1664525u + 1013904223u;
                token = static_cast<int32_t>((state_ >> 12) % static_cast<uint32_t>(vocab_));
                break;
            }
            out[static_cast<size_t>(i)] = token;
        }
        return true;
    }

    void truncate(int64_t length) override { (void)length; }

private:
    int32_t reference(int64_t index) const {
        if (index < 0 || index >= static_cast<int64_t>(continuation_.size())) return 0;
        return continuation_[static_cast<size_t>(index)];
    }

    int64_t block_size_;
    Mode mode_;
    int64_t prompt_count_;
    std::vector<int32_t> continuation_;
    int64_t vocab_;
    uint32_t state_ = 0x9e3779b9u;
};

struct Run {
    SpeculativeResult result;
    bool ok = false;
};

// Runs the CPU adapters. `drafter_override` lets a scripted drafter drive the
// loop while the target stays the real model.
Run run_cpu(Model& model, std::span<const int32_t> prompt, int64_t max_new, int64_t width,
            std::span<const int32_t> eos, SpecDrafter* drafter_override = nullptr,
            int64_t capacity = 64, AdaptiveDraftWidth* adaptive = nullptr) {
    Run run;
    GlimmerKvCache target_cache;
    DrafterKvCache drafter_cache;
    std::string error;
    if (!target_cache.init(model.target_config, capacity, error)) {
        std::printf("FAIL target cache init: %s\n", error.c_str());
        return run;
    }
    if (!drafter_cache.init(model.drafter_config, capacity, error)) {
        std::printf("FAIL drafter cache init: %s\n", error.c_str());
        return run;
    }
    CpuSpecTarget target(model.target, target_cache, model.taps);
    CpuSpecDrafter real(model.drafter, drafter_cache, model.target);
    SpecDrafter& drafter = drafter_override != nullptr ? *drafter_override : real;
    if (adaptive != nullptr) {
        run.ok = speculative_greedy_adaptive(target, drafter, prompt, max_new, *adaptive, eos,
                                             run.result, error);
    } else {
        run.ok = speculative_greedy(target, drafter, prompt, max_new, width, eos, run.result, error);
    }
    if (!run.ok) std::printf("FAIL speculative_greedy: %s\n", error.c_str());
    return run;
}

std::vector<int32_t> plain_reference(Model& model, std::span<const int32_t> prompt,
                                     int64_t max_new, std::span<const int32_t> eos,
                                     int64_t capacity = 64) {
    Run run = run_cpu(model, prompt, max_new, 0, eos, nullptr, capacity);
    check(run.ok, "the plain greedy reference runs");
    return run.result.tokens;
}

// ---------------------------------------------------------------------------
// Lossless across the fixed draft widths
// ---------------------------------------------------------------------------
void test_widths() {
    Model model = make_model();
    const std::vector<int32_t> prompt = make_prompt(20);
    const std::vector<int32_t> eos;
    const int64_t max_new = 16;
    const std::vector<int32_t> reference =
        plain_reference(model, prompt, max_new, eos);
    check(static_cast<int64_t>(reference.size()) == max_new,
          "the reference produced the full budget");

    for (int64_t width : {1, 3, 7, 15}) {
        Run run = run_cpu(model, prompt, max_new, width, eos);
        check(run.ok, "width " + std::to_string(width) + " runs");
        check(run.result.tokens == reference,
              "width " + std::to_string(width) + " reproduces the greedy sequence");
        check(run.result.stats.drafted > 0, "width " + std::to_string(width) + " drafted");
        check(run.result.stats.target_forwards <= max_new + 1,
              "width " + std::to_string(width) + " never costs more than plain decoding");

        // The real drafter never sees a rejected row: its cache must end at the
        // number of committed positions.
        check(run.result.stats.accepted <= run.result.stats.drafted,
              "accepted never exceeds drafted");
    }

    // A draft width wider than the block is clamped, not an error.
    Run clamped = run_cpu(model, prompt, max_new, 64, eos);
    check(clamped.ok && clamped.result.tokens == reference, "an oversized width is clamped");
}

// ---------------------------------------------------------------------------
// Adaptive draft width
// ---------------------------------------------------------------------------
void test_adaptive_policy() {
    // High acceptance: 3 -> 15 and stay there.
    {
        AdaptiveDraftWidth policy;
        check(policy.next_width() == 3, "adaptive starts with a cheap width-3 probe");
        policy.observe(3, 3, 0.05);
        check(policy.next_width() == 15, "high width-3 acceptance jumps to width 15");
        policy.observe(15, 7, 0.09);
        check(policy.next_width() == 15, "a strong width-15 sample is confirmed");
        policy.observe(15, 7, 0.09);
        policy.observe(15, 7, 0.09);
        policy.observe(15, 7, 0.09);
        check(policy.explored(), "the exploration ends after width 15");
        check(policy.current_width() == 15, "high acceptance selects width 15");
    }

    // Zero acceptance: plain decoding, and no probe is attempted because the
    // drafter has nothing to offer at this context.
    {
        AdaptiveDraftWidth policy;
        policy.observe(3, 0, 0.06);
        check(policy.next_width() == 0, "zero width-3 acceptance measures plain decoding");
        policy.observe(0, 0, 0.03);
        check(policy.current_width() == 0, "zero acceptance selects plain decoding");
        for (int i = 0; i < 256; ++i) {
            check(policy.next_width() == 0, "zero acceptance never probes");
            policy.observe(0, 0, 0.03);
        }
        check(policy.probes() == 0, "zero acceptance records no probe");
    }

    // Low but nonzero acceptance: plain, then a strong probe recovers.
    {
        AdaptiveDraftWidth policy;
        policy.observe(3, 1, 0.20);
        check(policy.next_width() == 7, "one accepted token compares width 7");
        policy.observe(7, 0, 0.30);
        check(policy.next_width() == 0, "low width-7 acceptance measures plain decoding");
        policy.observe(0, 0, 0.03);
        check(policy.explored(), "the plain measurement ends the exploration");
        check(policy.current_width() == 0, "low acceptance selects plain decoding");

        int64_t probed = -1;
        for (int i = 0; i < 128 && probed < 0; ++i) {
            const int64_t width = policy.next_width();
            if (width > 0) {
                probed = width;
                policy.observe(width, 20, 0.05);
                break;
            }
            policy.observe(0, 0, 0.03);
        }
        check(probed == 3, "the low-cost probe uses the best speculative width");
        check(policy.probes() >= 1, "the policy records its probes");
        check(policy.current_width() == 3, "a strong probe recovers from plain decoding");
        check(policy.switches() >= 1, "the recovery is recorded as a switch");
    }

    // Medium acceptance: 3 -> 7 -> 15, then compare all three.
    {
        AdaptiveDraftWidth policy;
        policy.observe(3, 1, 0.05);
        check(policy.next_width() == 7, "medium width-3 acceptance compares width 7");
        policy.observe(7, 2, 0.09);
        check(policy.next_width() == 15, "medium acceptance compares width 15");
        policy.observe(15, 3, 0.12);
        check(policy.next_width() == 15, "a medium width-15 sample is confirmed");
        policy.observe(15, 3, 0.12);
        policy.observe(15, 3, 0.12);
        policy.observe(15, 3, 0.12);
        check(policy.explored(), "the three-width exploration ends");
        check(policy.current_width() == 3, "the measured cost keeps the fastest width");
    }

    // Below one accepted token per round, plain decoding is measured before a
    // speculative width is adopted. The 3 -> 15 order is synthetic here: it
    // reaches the decide() branch with a measured width 15 and no plain sample.
    {
        AdaptiveDraftWidth policy;
        policy.observe(3, 0, 0.06);
        policy.observe(15, 0, 0.12);
        check(policy.next_width() == 0, "sub-unit acceptance measures plain decoding");
        policy.observe(0, 0, 0.03);
        check(policy.current_width() == 0, "plain decoding wins on measured throughput");
    }
}

void test_adaptive_lossless() {
    Model model = make_model();
    const std::vector<int32_t> prompt = make_prompt(20);
    const std::vector<int32_t> eos;
    const int64_t max_new = 16;
    const std::vector<int32_t> reference = plain_reference(model, prompt, max_new, eos);

    auto check_width = [&](const SpeculativeStats& stats, const char* name) {
        const int64_t width = stats.final_width;
        check(width == 0 || width == 3 || width == 7 || width == 15,
              std::string(name) + " ends on a supported width");
        check(stats.rounds_width_0 + stats.rounds_width_3 + stats.rounds_width_7 +
                      stats.rounds_width_15 ==
                  stats.rounds,
              std::string(name) + " accounts for every round");
    };

    {
        AdaptiveDraftWidth policy;
        Run run = run_cpu(model, prompt, max_new, 0, eos, nullptr, 64, &policy);
        check(run.ok, "adaptive width with the real drafter runs");
        check(run.result.tokens == reference, "adaptive width stays lossless");
        check_width(run.result.stats, "adaptive real drafter");
    }

    const std::vector<int32_t> long_reference =
        plain_reference(model, prompt, max_new + 16, eos);
    const std::vector<int32_t> short_reference(long_reference.begin(),
                                               long_reference.begin() + max_new);
    struct Case {
        ScriptedDrafter::Mode mode;
        const char* name;
    };
    for (const Case& c : {Case{ScriptedDrafter::Mode::kAgree, "adaptive full accept"},
                          Case{ScriptedDrafter::Mode::kReject, "adaptive forced reject"},
                          Case{ScriptedDrafter::Mode::kFirstOnly, "adaptive first-only"},
                          Case{ScriptedDrafter::Mode::kRandom, "adaptive random"}}) {
        ScriptedDrafter drafter(model.drafter_config.block_size, c.mode,
                                static_cast<int64_t>(prompt.size()), long_reference, 512);
        AdaptiveDraftWidth policy;
        Run run = run_cpu(model, prompt, max_new, 0, eos, &drafter, 64, &policy);
        check(run.ok, std::string(c.name) + " runs");
        check(run.result.tokens == short_reference, std::string(c.name) + " stays lossless");
        check_width(run.result.stats, c.name);
    }
}

// ---------------------------------------------------------------------------
// Scripted accept / reject
// ---------------------------------------------------------------------------
void test_scripted() {
    Model model = make_model();
    const std::vector<int32_t> prompt = make_prompt(20);
    const std::vector<int32_t> eos;
    const int64_t max_new = 12;
    // The scripted drafter reads the reference continuation ahead of the emitted
    // prefix, so it needs one block of look-ahead beyond the budget.
    const std::vector<int32_t> long_reference =
        plain_reference(model, prompt, max_new + 16, eos);
    const std::vector<int32_t> reference(long_reference.begin(),
                                         long_reference.begin() + max_new);
    check(static_cast<int64_t>(long_reference.size()) == max_new + 16,
          "the reference continuation is long enough");

    const int64_t block = model.drafter_config.block_size;

    struct Case {
        ScriptedDrafter::Mode mode;
        const char* name;
    };
    for (const Case& c : {Case{ScriptedDrafter::Mode::kAgree, "full accept"},
                          Case{ScriptedDrafter::Mode::kReject, "forced reject"},
                          Case{ScriptedDrafter::Mode::kFirstOnly, "first-only accept"},
                          Case{ScriptedDrafter::Mode::kRandom, "random proposals"}}) {
        ScriptedDrafter drafter(block, c.mode, static_cast<int64_t>(prompt.size()),
                                long_reference, 512);
        Run run = run_cpu(model, prompt, max_new, 7, eos, &drafter);
        check(run.ok, std::string(c.name) + " runs");
        check(run.result.tokens == reference, std::string(c.name) + " stays lossless");
        const SpeculativeStats& stats = run.result.stats;
        if (c.mode == ScriptedDrafter::Mode::kAgree) {
            check(stats.accepted == stats.drafted, "full accept accepted every proposal");
            check(stats.plain_steps == 0, "full accept never fell back to a plain step");
            check(stats.rounds < max_new, "full accept needed fewer rounds than tokens");
        } else if (c.mode == ScriptedDrafter::Mode::kReject) {
            check(stats.accepted == 0, "forced reject accepted nothing");
            check(stats.rounds == max_new, "forced reject decoded one token per round");
            check(stats.drafted > 0, "forced reject still proposed");
        } else if (c.mode == ScriptedDrafter::Mode::kFirstOnly) {
            check(stats.accepted == stats.rounds,
                  "first-only accept accepted exactly one proposal per round");
            check(stats.rounds < max_new, "first-only accept still amortised the round");
        }
    }
}

// ---------------------------------------------------------------------------
// EOS
// ---------------------------------------------------------------------------
void test_eos() {
    Model model = make_model();
    const std::vector<int32_t> prompt = make_prompt(20);
    const std::vector<int32_t> none;
    const std::vector<int32_t> reference = plain_reference(model, prompt, 16, none);
    check(reference.size() > 8, "reference is long enough to place an EOS");

    const std::vector<int32_t> eos{reference[5]};
    const std::vector<int32_t> plain = plain_reference(model, prompt, 16, eos);
    check(plain.size() <= 6, "the plain loop stops at the EOS token");

    for (int64_t width : {1, 3, 7, 15}) {
        Run run = run_cpu(model, prompt, 16, width, eos);
        check(run.ok, "EOS run at width " + std::to_string(width));
        check(run.result.tokens == plain,
              "EOS stops at the same token at width " + std::to_string(width));
        check(run.result.stopped_on_eos, "EOS flag is set");
        check(!run.result.tokens.empty() && run.result.tokens.back() == eos[0],
              "the EOS token itself is emitted");
    }
}

// Compares a 16-row block forward against 16 one-token forwards of the same
// tokens, which must agree row for row.
void test_block_matches_sequential() {
    Model model = make_model();
    const GlimmerConfig& cfg = model.target_config;
    const std::vector<int32_t> prompt = make_prompt(20);
    std::string error;
    const int64_t rows = 16;
    std::vector<int32_t> tokens(static_cast<size_t>(rows));
    uint32_t state = 7u;
    for (int64_t i = 0; i < rows; ++i) {
        state = state * 1664525u + 1013904223u;
        tokens[static_cast<size_t>(i)] = static_cast<int32_t>((state >> 16) % 512u);
    }
    std::vector<float> prompt_logits(static_cast<size_t>(prompt.size() * cfg.vocab));
    std::vector<float> prompt_taps(static_cast<size_t>(prompt.size() * model.taps.size() * cfg.hidden));
    GlimmerKvCache a;
    GlimmerKvCache b;
    check(a.init(cfg, 64, error) && b.init(cfg, 64, error), "block/sequential caches init");
    const GlimmerTapOutput view{std::span<const int64_t>(model.taps), prompt_taps};
    check(glimmer_forward_cpu_taps(model.target, a, prompt, 0, prompt_logits, view, error),
          "block/sequential prompt a: " + error);
    check(glimmer_forward_cpu_taps(model.target, b, prompt, 0, prompt_logits, view, error),
          "block/sequential prompt b: " + error);

    std::vector<float> block_logits(static_cast<size_t>(rows * cfg.vocab));
    std::vector<float> block_taps(static_cast<size_t>(rows * model.taps.size() * cfg.hidden));
    check(glimmer_forward_cpu_taps(
              model.target, a, tokens, 20, block_logits,
              GlimmerTapOutput{std::span<const int64_t>(model.taps), block_taps}, error),
          "block forward: " + error);

    std::vector<float> seq_logits(static_cast<size_t>(cfg.vocab));
    std::vector<float> seq_taps(static_cast<size_t>(model.taps.size() * cfg.hidden));
    for (int64_t i = 0; i < rows; ++i) {
        const int32_t token = tokens[static_cast<size_t>(i)];
        check(glimmer_forward_cpu_taps(
                  model.target, b, std::span<const int32_t>(&token, 1), 20 + i, seq_logits,
                  GlimmerTapOutput{std::span<const int64_t>(model.taps), seq_taps}, error),
              "sequential forward: " + error);
        const float* block_row = block_logits.data() + i * cfg.vocab;
        bool same = true;
        for (int64_t v = 0; v < cfg.vocab; ++v) {
            if (block_row[v] != seq_logits[static_cast<size_t>(v)]) same = false;
        }
        check(same, "block row " + std::to_string(i) + " equals the sequential forward");
        check(std::memcmp(block_taps.data() + i * model.taps.size() * cfg.hidden,
                          seq_taps.data(), static_cast<size_t>(model.taps.size() * cfg.hidden) *
                                               sizeof(float)) == 0,
              "block tap row " + std::to_string(i) + " equals the sequential tap");
    }
}

// ---------------------------------------------------------------------------
// Rollback of both cache families
// ---------------------------------------------------------------------------
bool live_region_equal_impl(const GlimmerConfig& cfg, const GlimmerKvCache& a,
                            const GlimmerKvCache& b, int64_t keep, bool verbose) {
    const int64_t hd = cfg.head_dim;
    const int64_t groups = hd / cfg.global_kv_group;
    const int64_t packed_row = hd / 2;
    const int64_t first_swa = std::max<int64_t>(0, keep - cfg.ring_slots());
    for (int64_t l = 0; l < cfg.layers; ++l) {
        const GlimmerLayerCache& x = a.layers[static_cast<size_t>(l)];
        const GlimmerLayerCache& y = b.layers[static_cast<size_t>(l)];
        for (int64_t p = first_swa; p < keep; ++p) {
            if (!cfg.global_layer(l)) {
                const int64_t slot = p % cfg.ring_slots();
                for (int64_t h = 0; h < cfg.kv_heads; ++h) {
                    const int64_t base = (h * cfg.ring_slots() + slot) * hd;
                    if (std::memcmp(x.k.data() + base, y.k.data() + base,
                                    static_cast<size_t>(hd) * sizeof(uint16_t)) != 0) {
                        if (verbose) {
                            std::printf("FAIL live region differs: swa k layer=%lld pos=%lld\n",
                                        (long long)l, (long long)p);
                        }
                        return false;
                    }
                    if (std::memcmp(x.v.data() + base, y.v.data() + base,
                                    static_cast<size_t>(hd) * sizeof(uint16_t)) != 0) {
                        return false;
                    }
                }
            } else {
                for (int64_t h = 0; h < cfg.kv_heads; ++h) {
                    const int64_t bp = (h * a.capacity + p) * packed_row;
                    const int64_t bq = (h * a.capacity + p) * groups;
                    if (std::memcmp(x.k_packed.data() + bp, y.k_packed.data() + bp,
                                    static_cast<size_t>(packed_row)) != 0) {
                        if (verbose) {
                            std::printf("FAIL live region differs: global k layer=%lld pos=%lld\n",
                                        (long long)l, (long long)p);
                        }
                        return false;
                    }
                    if (std::memcmp(x.v_packed.data() + bp, y.v_packed.data() + bp,
                                    static_cast<size_t>(packed_row)) != 0) return false;
                    using Field = std::vector<uint16_t> GlimmerLayerCache::*;
                    for (Field field : {&GlimmerLayerCache::k_scale, &GlimmerLayerCache::k_offset,
                                        &GlimmerLayerCache::v_scale,
                                        &GlimmerLayerCache::v_offset}) {
                        const std::vector<uint16_t>& xs = x.*field;
                        const std::vector<uint16_t>& ys = y.*field;
                        if (std::memcmp(xs.data() + bq, ys.data() + bq,
                                        static_cast<size_t>(groups) * sizeof(uint16_t)) != 0) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

bool live_region_equal(const GlimmerConfig& cfg, const GlimmerKvCache& a,
                       const GlimmerKvCache& b, int64_t keep) {
    return live_region_equal_impl(cfg, a, b, keep, false);
}

void test_rollback() {
    Model model = make_model();
    const GlimmerConfig& cfg = model.target_config;
    const std::vector<int32_t> prompt = make_prompt(21);
    const std::vector<int32_t> eos;
    const std::vector<int32_t> reference = plain_reference(model, prompt, 16, eos);

    // A verify block of 16 rows starting at position 21 wraps the 8-slot ring
    // twice and touches the global INT4 cache too.
    const int64_t position = 21;
    const int64_t n = 15;
    const int64_t accepted = 0; // forced reject keeps only the anchor
    const int64_t keep = position + accepted + 1;

    std::vector<int32_t> block(static_cast<size_t>(n + 1), 0);
    block[0] = reference[0];
    for (int64_t i = 0; i < n; ++i) {
        block[static_cast<size_t>(i + 1)] = (reference[static_cast<size_t>(1 + i)] + 1) % 512;
    }

    std::string error;
    GlimmerKvCache base;
    check(base.init(cfg, 64, error), "base cache init");
    std::vector<float> logits(static_cast<size_t>(prompt.size() * cfg.vocab));
    std::vector<float> taps(static_cast<size_t>(prompt.size() * model.taps.size() * cfg.hidden));
    GlimmerTapOutput view{std::span<const int64_t>(model.taps), taps};
    check(glimmer_forward_cpu_taps(model.target, base, prompt, 0, logits, view, error),
          "prompt forward: " + error);

    // The expected state: the anchor committed, nothing else.
    GlimmerKvCache expected = base;
    std::vector<float> one_logits(static_cast<size_t>(cfg.vocab));
    std::vector<float> one_taps(static_cast<size_t>(model.taps.size() * cfg.hidden));
    const int32_t anchor = block[0];
    check(glimmer_forward_cpu_taps(model.target, expected, std::span<const int32_t>(&anchor, 1),
                                   position, one_logits,
                                   GlimmerTapOutput{std::span<const int64_t>(model.taps), one_taps},
                                   error),
          "anchor forward: " + error);

    for (bool suffix : {true, false}) {
        GlimmerKvCache cache = base;
        CpuSpecTarget target(model.target, cache, model.taps, suffix);
        std::vector<float> block_logits(static_cast<size_t>((n + 1) * cfg.vocab));
        std::vector<float> block_taps(
            static_cast<size_t>((n + 1) * model.taps.size() * cfg.hidden));
        check(target.forward(block, position, block_logits, block_taps, error),
              "verify block forward: " + error);
        target.rollback(keep);
        if (suffix) {
            // The device path keeps the committed rows and drops the rest.
            check(live_region_equal(cfg, cache, expected, keep),
                  "suffix rollback keeps exactly the committed rows");
        } else {
            // The whole-cache mode rewinds the round, including the anchor.
            check(live_region_equal(cfg, cache, base, keep),
                  "snapshot rollback restores the pre-round cache");
        }

        // The rejected rows did reach the cache, so the restore is not a no-op.
        GlimmerKvCache unreleased = base;
        CpuSpecTarget dirty(model.target, unreleased, model.taps, suffix);
        check(dirty.forward(block, position, block_logits, block_taps, error),
              "second verify block forward: " + error);
        check(!live_region_equal(cfg, unreleased, base, keep),
              "the rejected block really overwrote live cache entries");
    }

    // After a rejected round the loop must still produce the greedy sequence.
    ScriptedDrafter drafter(model.drafter_config.block_size, ScriptedDrafter::Mode::kReject,
                            static_cast<int64_t>(prompt.size()), reference, 512);
    Run run = run_cpu(model, prompt, 16, 15, eos, &drafter);
    check(run.ok, "rejected-round run");
    check(run.result.tokens == reference, "a rejected round leaves the target state intact");
    check(run.result.stats.accepted == 0, "the scripted drafter never agreed");
}

// ---------------------------------------------------------------------------
// Chunked prompt prefill (long-context regression)
// ---------------------------------------------------------------------------
// The speculative path prefills the prompt in bounded chunks instead of holding
// prompt_count * vocab logits. A prompt longer than the chunk must still start
// from exactly the same target state as the plain loop.
void test_chunked_prefill() {
    Model model = make_model();
    const int64_t capacity = 200;
    const std::vector<int32_t> prompt = make_prompt(130);
    const std::vector<int32_t> eos;
    const int64_t max_new = 8;

    GlimmerKvCache cache;
    std::string error;
    check(cache.init(model.target_config, capacity, error), "chunked prefill cache init");
    CpuSpecTarget target(model.target, cache, model.taps);
    check(target.prefill_rows() == 64, "the CPU target advertises a 64-row prefill chunk");

    const std::vector<int32_t> reference =
        plain_reference(model, prompt, max_new, eos, capacity);
    check(static_cast<int64_t>(reference.size()) == max_new,
          "the chunked-prefill reference produced the full budget");
    for (int64_t width : {3, 7}) {
        Run run = run_cpu(model, prompt, max_new, width, eos, nullptr, capacity);
        check(run.ok, "chunked prefill width " + std::to_string(width) + " runs");
        check(run.result.tokens == reference,
              "chunked prefill width " + std::to_string(width) + " stays lossless");
    }
    // The target always sees all 130 tokens, including two complete
    // chunks. Only the taps returned to a local drafter may be shortened.
    struct HistoryProbe final : SpecDrafter {
        explicit HistoryProbe(int64_t from) : start(from) {}
        int64_t start;
        std::vector<int64_t> offsets;
        std::vector<float> received;
        int64_t block_size() const override { return 4; }
        int64_t begin_prefill(int64_t tokens) override { return tokens == 130 ? start : -1; }
        bool append(std::span<const float> rows, int64_t first, std::string&) override {
            offsets.push_back(first);
            received.insert(received.end(), rows.begin(), rows.end());
            return true;
        }
        bool propose(int32_t, int64_t, int64_t n, std::span<int32_t> out, std::string&) override {
            std::fill_n(out.begin(), n, 1);
            return true;
        }
        void truncate(int64_t) override {}
    };
    HistoryProbe full(0), suffix(123);
    for (auto* p : {&full, &suffix}) {
        Run run = run_cpu(model, prompt, max_new, 3, eos, p, capacity);
        check(run.ok && run.result.tokens == reference, "full target history with local taps");
    }
    const size_t skip = 123 * model.taps.size() * model.target_config.hidden;
    check(suffix.offsets.size() >= 2 && suffix.offsets[0] == 123 && suffix.offsets[1] == 128,
          "suffix starts inside the second prefill chunk");
    check(suffix.received.size() + skip == full.received.size() &&
              std::memcmp(suffix.received.data(), full.received.data() + skip,
                          suffix.received.size() * sizeof(float)) == 0,
          "live drafter taps match original history and subsequent committed rows");
    for (int64_t first : {-1, 131}) {
        HistoryProbe invalid(first);
        SpeculativeResult out;
        check(!speculative_greedy(target, invalid, prompt, max_new, 3, eos, out, error) &&
                  invalid.received.empty(),
              "reject out-of-range drafter prompt start");
    }

}

// ---------------------------------------------------------------------------
// Bounds and error paths
// ---------------------------------------------------------------------------
void test_bounds() {
    Model model = make_model();
    const std::vector<int32_t> prompt = make_prompt(20);
    const std::vector<int32_t> eos;

    // The context limit clamps the verify block instead of overflowing.
    const int64_t capacity = 24;
    const std::vector<int32_t> reference = plain_reference(model, prompt, 16, eos, capacity);
    check(static_cast<int64_t>(reference.size()) == capacity - 20,
          "the reference stops at the context limit");
    for (int64_t width : {1, 7, 15}) {
        Run run = run_cpu(model, prompt, 16, width, eos, nullptr, capacity);
        check(run.ok, "context-limited run at width " + std::to_string(width));
        check(run.result.tokens == reference,
              "context-limited width " + std::to_string(width) + " stays lossless");
    }

    // A zero budget still runs the prompt and emits nothing.
    Run zero = run_cpu(model, prompt, 0, 7, eos);
    check(zero.ok && zero.result.tokens.empty(), "a zero budget emits nothing");

    // Error paths.
    std::string error;
    GlimmerKvCache target_cache;
    DrafterKvCache drafter_cache;
    check(target_cache.init(model.target_config, 64, error), "error-path cache init");
    check(drafter_cache.init(model.drafter_config, 64, error), "error-path drafter init");
    CpuSpecTarget target(model.target, target_cache, model.taps);
    CpuSpecDrafter drafter(model.drafter, drafter_cache, model.target);
    SpeculativeResult out;

    const std::vector<int32_t> empty;
    check(!speculative_greedy(target, drafter, empty, 4, 3, eos, out, error),
          "an empty prompt is rejected");
    check(!error.empty(), "the empty-prompt error explains itself");
    std::vector<int32_t> bad = prompt;
    bad[3] = 512;
    check(!speculative_greedy(target, drafter, bad, 4, 3, eos, out, error),
          "an out-of-range prompt token is rejected");
    const std::vector<int32_t> too_long = make_prompt(65);
    check(!speculative_greedy(target, drafter, too_long, 4, 3, eos, out, error),
          "a prompt longer than the context is rejected");
    check(!speculative_greedy(target, drafter, prompt, -1, 3, eos, out, error),
          "a negative budget is rejected");
    check(!speculative_greedy(target, drafter, prompt, 4, -1, eos, out, error),
          "a negative draft width is rejected");
}

} // namespace

int main() {
    try {
        namespace feedback = uka::glimmer::gpu::feedback_test;
        auto cases = feedback::cases();
        for (auto& item : cases) feedback::run(item);
        feedback::verify(cases);
        feedback::negative(cases);
        feedback::multi();
        std::printf("CPU speculative transitions checked %zu cases and recovery\n", cases.size());
    } catch (const std::exception& e) {
        check(false, std::string("CPU speculation state ") + e.what());
    }
    test_widths();
    test_adaptive_policy();
    test_adaptive_lossless();
    test_scripted();
    test_eos();
    test_rollback();
    test_block_matches_sequential();
    test_chunked_prefill();
    test_bounds();
    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("glimmer DFlash-2 speculative decoding: all checks passed\n");
    return 0;
}
