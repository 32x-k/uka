#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace uka {
class ToolCallLogitGuard;

// Borrowed by the sampler for one request. Probing a row never advances state.
struct TokenMask {
    virtual ~TokenMask() = default;
    virtual void apply(std::span<float> logits) const = 0;
    virtual bool accept(int32_t id) = 0;
};

struct SamplingParams {
    float temperature = 0;
    float top_p = 0.95f;
    int top_k = 40;
    float min_p = 0;
    float presence_penalty = 0;
    float frequency_penalty = 0;
    float repetition_penalty = 1;
    float draft_temperature = -1;
    uint64_t seed = 0; // zero requests entropy, as in the original engine
    const ToolCallLogitGuard* tool_guard = nullptr;

    TokenMask* grammar = nullptr;

    float draft_temp() const { return draft_temperature >= 0 ? draft_temperature : temperature; }
    bool valid() const {
        return std::isfinite(temperature) && temperature >= 0 && top_p > 0 && top_p <= 1 &&
               top_k >= 0 && min_p >= 0 && min_p <= 1 &&
               std::abs(presence_penalty) <= 2 && std::abs(frequency_penalty) <= 2 &&
               std::isfinite(repetition_penalty) && repetition_penalty > 0 &&
               std::isfinite(draft_temperature);
    }
    bool plain_argmax() const {
        return !grammar && temperature == 0 && presence_penalty == 0 && frequency_penalty == 0 &&
               repetition_penalty == 1;
    }
    // Qwen also has an exact legacy penalized greedy verifier.
    bool legacy_greedy() const {
        return !grammar && temperature == 0 && presence_penalty == 0 && frequency_penalty == 0 &&
               repetition_penalty >= 1;
    }
};

namespace sampling {
inline constexpr size_t window = 128;
struct Candidate {
    double value;
    int32_t id;
};

#ifdef __HIPCC__
#define UKA_SAMPLE_HD __host__ __device__
#else
#define UKA_SAMPLE_HD
#endif
UKA_SAMPLE_HD inline bool before(Candidate a, Candidate b) {
    return a.value > b.value || (a.value == b.value && a.id < b.id);
}

UKA_SAMPLE_HD inline double adjust(float x, uint32_t count, const SamplingParams& p) {
    // Ignore NaN and -inf. Positive infinities share the limiting mass.
    if (x != x) return -INFINITY;
    // Preserve the original Qwen penalized greedy arithmetic (one FP32
    // operation per occurrence). A sampled request applies repetition once.
    if (p.temperature == 0 && p.presence_penalty == 0 && p.frequency_penalty == 0 &&
        p.repetition_penalty > 1) {
        for (uint32_t i = 0; i < count; ++i)
            x = x > 0 ? x / p.repetition_penalty : x * p.repetition_penalty;
        return x;
    }
    double y = x;
    if (count) {
        y = y > 0 ? y / p.repetition_penalty : y * p.repetition_penalty;
        y -= p.presence_penalty + double(count) * p.frequency_penalty;
    }
    return y;
}

UKA_SAMPLE_HD inline double weight(double x, double peak, const SamplingParams& p) {
    if (x == -INFINITY) return 0;
    if (x == peak) return 1;
    if (p.temperature == 0) return 0;
    const double w = ::exp((x - peak) / p.temperature);
    return w >= p.min_p ? w : 0;
}

UKA_SAMPLE_HD inline double uniform(uint64_t bits) {
    return double(bits >> 11) * 0x1.0p-53;
}
#undef UKA_SAMPLE_HD

// Independent host sort and nucleus calculation. Returned values are normalized.
inline std::vector<Candidate> distribution(std::span<const float> logits,
                                          std::span<const int32_t> history,
                                          const SamplingParams& p) {
    if (!p.valid() || logits.empty() || logits.size() > INT32_MAX) return {};
    std::vector<float> masked;
    if (p.grammar) {
        masked.assign(logits.begin(), logits.end());
        p.grammar->apply(masked);
        logits = masked;
    }
    std::vector<uint32_t> counts(logits.size());
    for (int32_t id : history.last(std::min(window, history.size())))
        if (uint32_t(id) < counts.size()) ++counts[id];
    std::vector<Candidate> rows;
    rows.reserve(logits.size());
    for (int i = 0; i < int(logits.size()); ++i) {
        double x = adjust(logits[i], counts[i], p);
        if (x != -INFINITY) rows.push_back({x, i});
    }
    if (rows.empty()) return {};
    size_t k = p.temperature == 0 ? 1 : p.top_k ? std::min(size_t(p.top_k), rows.size()) : rows.size();
    std::partial_sort(rows.begin(), rows.begin() + k, rows.end(), before);
    rows.resize(k);
    const double peak = rows.front().value;
    double sum = 0;
    for (auto& row : rows) {
        row.value = weight(row.value, peak, p);
        sum += row.value;
    }
    double mass = 0;
    size_t keep = 0;
    while (keep < k && rows[keep].value > 0 && (p.top_p == 1 || mass < p.top_p * sum))
        mass += rows[keep++].value;
    rows.resize(keep);
    for (auto& row : rows) row.value /= mass;
    return rows;
}

inline int32_t sample(std::span<const float> logits, std::span<const int32_t> history,
                      const SamplingParams& p, uint64_t bits) {
    auto rows = distribution(logits, history, p);
    const double r = uniform(bits);
    double acc = 0;
    for (auto row : rows) {
        acc += row.value;
        if (r < acc) return row.id;
    }
    return rows.empty() ? -1 : rows.back().id;
}

// Request-local state for executors that already expose a host logits row.
class Sampler {
    SamplingParams params_;
    std::mt19937_64 rng_;
    std::vector<int32_t> history_;
public:
    void reset(const SamplingParams& p, std::span<const int32_t> prompt) {
        params_ = p;
        history_.clear();
        if (!active()) return;
        rng_.seed(p.seed ? p.seed : std::random_device{}());
        history_.assign(prompt.begin(), prompt.end());
    }
    bool active() const { return !params_.plain_argmax(); }
    size_t position() const { return history_.size(); }
    int32_t next(std::span<const float> logits) {
        const int32_t id = sample(logits, history_, params_, rng_());
        if (id >= 0 && params_.grammar && !params_.grammar->accept(id)) return -1;
        if (id >= 0) history_.push_back(id);
        return id;
    }
};
} // namespace sampling
} // namespace uka
