// uka-draft-calib-test: CPU-only Monte Carlo validation of the stochastic
// speculative-sampling primitives in uka/spec_sampling.hpp — the exact code
// path the engine uses for --temp > 0 verification plus --draft-temp
// calibration of the DFlash2 proposal lattice.
//
//   1. Losslessness: accept min(1, p/q) + residual norm(max(0, p - q)) must
//      reproduce the truncated target distribution p exactly (TV + chi2).
//   2. Calibration: sweeping the draft temperature must measurably improve
//      the acceptance probability / expected accepted length over a
//      mismatched draft.
//   3. Greedy parity: temperature <= 0 behaves exactly like the legacy
//      deterministic accept-iff-argmax rule.

#include "uka/spec_sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using uka::spec::Dist;
using uka::spec::Verdict;

int g_checks = 0;

void check(bool ok, const char* description) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}

// ---- synthetic logits -------------------------------------------------

// "Model" logits: mixture of a low-frequency prior plus per-id noise so the
// resulting distribution has a realistic head + tail.
std::vector<float> make_logits(std::mt19937_64& rng, int n, double scale) {
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<float> l(n);
    for (int i = 0; i < n; ++i) l[i] = float(scale * g(rng));
    // A few dominant modes.
    const int modes = std::max(1, n / 64);
    for (int m = 0; m < modes; ++m) {
        const int i = int(rng() % uint64_t(n));
        l[i] += float(2.5 * scale + 0.5 * scale * g(rng));
    }
    return l;
}

// Draft logits that approximate but do not equal the target's.
std::vector<float> drift_logits(const std::vector<float>& target,
                                std::mt19937_64& rng, double noise) {
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<float> l = target;
    for (auto& v : l) v += float(noise * g(rng));
    return l;
}

// Distribution from an explicit logit list via the tempered helper.
Dist dist_from_logits(const std::vector<float>& logits, double temp,
                      int support /*>0: keep only the top-`support` entries*/) {
    std::vector<float> work = logits;
    if (support > 0 && support < int(work.size())) {
        std::vector<int> idx(work.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = int(i);
        std::partial_sort(idx.begin(), idx.begin() + support, idx.end(),
                          [&](int a, int b) { return work[a] > work[b]; });
        std::vector<char> keep(work.size(), 0);
        for (int i = 0; i < support; ++i) keep[idx[i]] = 1;
        for (size_t i = 0; i < work.size(); ++i) {
            if (!keep[i]) work[i] = -1e30f;
        }
    }
    std::vector<double> w(work.size());
    uka::spec::tempered_probs(work.data(), int(work.size()), temp, w.data());
    Dist d;
    for (size_t i = 0; i < work.size(); ++i) {
        if (w[i] > 0.0) {
            d.toks.push_back(int32_t(i));
            d.probs.push_back(w[i]);
        }
    }
    return d;
}

// Sample one token from a sparse distribution.
int32_t draw(const Dist& d, std::mt19937_64& rng) {
    double sum = 0.0;
    for (double p : d.probs) sum += p;
    const int i = uka::spec::categorical(d.probs.data(), int(d.probs.size()), sum, rng);
    return d.toks[i];
}

// ---- distribution statistics ------------------------------------------

double tv_distance(const std::unordered_map<int32_t, double>& emp, const Dist& p) {
    double tv = 0.0;
    for (size_t i = 0; i < p.toks.size(); ++i) {
        const auto it = emp.find(p.toks[i]);
        const double e = (it == emp.end()) ? 0.0 : it->second;
        tv += std::fabs(e - p.probs[i]);
    }
    for (const auto& kv : emp) {
        if (std::find(p.toks.begin(), p.toks.end(), kv.first) == p.toks.end()) {
            tv += kv.second; // mass outside p's support (should be 0)
        }
    }
    return 0.5 * tv;
}

// Chi-square over bins with expected >= 5 (df = bins - 1). Returns {chi2, df}.
std::pair<double, int> chi_square(const std::unordered_map<int32_t, int>& counts,
                                  const Dist& p, int trials) {
    double chi2 = 0.0;
    int bins = 0;
    int other_obs = 0;
    double other_exp = 0.0; // expected count (already scaled by `trials`)
    for (size_t i = 0; i < p.toks.size(); ++i) {
        const double exp_i = trials * p.probs[i];
        const auto it = counts.find(p.toks[i]);
        const int obs = (it == counts.end()) ? 0 : it->second;
        if (exp_i >= 5.0) {
            chi2 += (obs - exp_i) * (obs - exp_i) / exp_i;
            ++bins;
        } else {
            other_obs += obs;
            other_exp += exp_i;
        }
    }
    for (const auto& kv : counts) {
        if (std::find(p.toks.begin(), p.toks.end(), kv.first) == p.toks.end()) {
            other_obs += kv.second; // counts outside p support
        }
    }
    if (other_exp >= 5.0) {
        chi2 += (other_obs - other_exp) * (other_obs - other_exp) / other_exp;
        ++bins;
    } else if (other_exp > 0.0 || other_obs > 0) {
        // Tiny merged cell: only fail loudly on real leakage.
        check(other_obs <= int(other_exp + 3.0 * std::sqrt(other_exp + 1.0) + 10.0),
              "residual mass leaked outside the truncated support");
    }
    return {chi2, std::max(1, bins - 1)};
}

// Wilson–Hilferty chi-square quantile (approx).
double chi2_quantile(int df, double z) {
    const double t = 1.0 - 2.0 / (9.0 * df) + z * std::sqrt(2.0 / (9.0 * df));
    return df * t * t * t;
}

// ---- full pipeline simulation ------------------------------------------

struct SimResult {
    std::unordered_map<int32_t, int> counts;
    double accept_rate = 0.0; // fraction of drafted positions accepted
    double mean_accept_prob = 0.0;
};

// trials independent single-position speculative rounds: draw x ~ q, verify
// against p, record the emitted token.
SimResult simulate(const Dist& p, const Dist& q, int trials, uint64_t seed) {
    std::mt19937_64 rng(seed);
    SimResult r;
    long acc = 0;
    double ap = 0.0;
    for (int t = 0; t < trials; ++t) {
        const int32_t draft = draw(q, rng);
        const Verdict v = uka::spec::verify_token(
            p.toks.data(), p.probs.data(), int(p.toks.size()),
            draft, q.toks.data(), q.probs.data(), int(q.toks.size()), rng);
        check(v.token >= 0, "verify emitted an invalid token");
        ++r.counts[v.token];
        acc += v.accepted ? 1 : 0;
        ap += v.accept_prob;
    }
    r.accept_rate = double(acc) / trials;
    r.mean_accept_prob = ap / trials;
    return r;
}

void expect_close(double got, double want, double tol, const char* what) {
    if (std::fabs(got - want) > tol) {
        std::fprintf(stderr, "FAIL: %s: got %.6f want %.6f (tol %.6f)\n", what, got, want, tol);
        std::exit(1);
    }
    ++g_checks;
}

struct Scenario {
    const char* name;
    int vocab;
    double target_scale;
    float  target_temp;
    int    top_k;
    float  top_p;
    double draft_noise;
    double draft_temp;
    int    draft_support;   // 0 = full vocab proposal
    int    trials;
    double tv_tol;
};

void run_scenario(const Scenario& s) {
    std::mt19937_64 rng(0xC0FFEE ^ uint64_t(s.vocab * 131 + int(s.draft_noise * 100)));
    const auto t_logits = make_logits(rng, s.vocab, s.target_scale);
    const auto d_logits = drift_logits(t_logits, rng, s.draft_noise);

    Dist p;
    uka::spec::target_dist(t_logits.data(), s.vocab, s.target_temp, s.top_k, s.top_p, p);
    check(!p.toks.empty(), "target distribution is empty");
    Dist q = dist_from_logits(d_logits, s.draft_temp, s.draft_support);
    check(!q.toks.empty(), "draft distribution is empty");

    const SimResult r = simulate(p, q, s.trials, uint64_t(s.vocab) * 2654435761u);

    std::unordered_map<int32_t, double> emp;
    for (const auto& kv : r.counts) emp[kv.first] = double(kv.second) / s.trials;
    const double tv = tv_distance(emp, p);
    const auto [chi2, df] = chi_square(r.counts, p, s.trials);
    const double crit = chi2_quantile(df, 3.719); // ~p = 1e-4
    const double alpha = uka::spec::expected_accept(p, q);

    std::printf("  %-44s V=%5d T=%4.2f Td=%4.2f |supp(p)|=%3zu |supp(q)|=%4zu"
                "  alpha=%.4f (meas %.4f)  TV=%.4f  chi2=%.1f/%d\n",
                s.name, s.vocab, s.target_temp, s.draft_temp,
                p.toks.size(), q.toks.size(), alpha, r.accept_rate, tv, chi2, df);

    check(tv < s.tv_tol, "empirical output distribution != target (TV too large)");
    check(chi2 < crit, "chi-square rejects target distribution");
    expect_close(r.accept_rate, alpha, 0.01, "empirical acceptance vs analytic alpha");
    // Every emitted token must lie inside the truncated target support.
    for (const auto& kv : r.counts) {
        check(std::find(p.toks.begin(), p.toks.end(), kv.first) != p.toks.end(),
              "emitted token outside target support");
    }
}

// =====================================================================
// 1. Losslessness under varied target/draft mismatch
// =====================================================================
void output_distribution_exact() {
    std::puts("[1] Output distribution == truncated target (Monte Carlo, >=100k trials)");
    const Scenario scens[] = {
        {"well-matched draft, Td=Tt",      512, 3.0, 0.8f, 64, 0.95f, 0.8, 0.8, 16, 200000, 0.02},
        {"full-vocab draft",               512, 3.0, 0.8f, 64, 0.95f, 0.8, 0.8,  0, 120000, 0.03},
        {"sharp draft / flat target",      384, 1.2, 1.3f, 128, 0.99f, 1.2, 0.4, 16, 150000, 0.03},
        {"flat draft / sharp target",      384, 4.0, 0.6f, 48, 0.90f, 1.5, 3.0, 16, 150000, 0.03},
        {"draft support misses p mass",    256, 3.5, 1.0f, 64, 1.00f, 6.0, 1.0, 12, 150000, 0.03},
        {"extreme temps Tt=2 Td=0.25",     320, 2.0, 2.0f, 96, 0.95f, 1.0, 0.25, 16, 150000, 0.03},
        {"tiny nucleus top_p=0.5 top_k=8", 256, 3.0, 0.9f, 8, 0.50f, 0.9, 0.9, 16, 150000, 0.025},
    };
    for (const auto& s : scens) run_scenario(s);
}

// =====================================================================
// 2. --draft-temp calibration improves acceptance
// =====================================================================
void calibration_improves_acceptance() {
    std::puts("[2] Draft-temperature calibration: acceptance vs Td");
    std::mt19937_64 rng(1234);
    const int V = 384;
    const auto t_logits = make_logits(rng, V, 2.0);
    const auto d_logits = drift_logits(t_logits, rng, 2.2); // good but imperfect drafter

    Dist p;
    uka::spec::target_dist(t_logits.data(), V, 1.0f, 128, 0.98f, p);

    const double tds[] = {0.15, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 4.0};
    double alphas[8];
    double best = 0.0, at_one = 0.0;
    for (int i = 0; i < 8; ++i) {
        Dist q = dist_from_logits(d_logits, tds[i], 16);
        alphas[i] = uka::spec::expected_accept(p, q);
        const SimResult r = simulate(p, q, 100000, 777u + uint64_t(i));
        expect_close(r.accept_rate, alphas[i], 0.008, "acceptance matches analytic alpha");
        std::printf("  Td=%4.2f  alpha=%.4f (measured %.4f)\n", tds[i], alphas[i], r.accept_rate);
        best = std::max(best, alphas[i]);
        if (tds[i] == 1.0) at_one = alphas[i];
    }
    // Sharpening a good drafter must beat the uncalibrated Td=1 and a soft
    // Td=4 draft; the calibrated optimum must beat the worst setting.
    check(alphas[1] > at_one, "Td=0.3 acceptance beats Td=1");
    check(alphas[0] >= alphas[1] - 0.01, "Td=0.15 near the acceptance optimum");
    check(at_one > alphas[7], "Td=1 acceptance beats Td=4");
    check(best > alphas[7] + 0.03, "calibration gives a meaningful improvement");

    // Expected accepted length over a K=8 draft chain: E = sum_k prod_j alpha_j.
    // Empirical chain: drafts drawn per position, sequential verify.
    {
        const int K = 8;
        Dist qs[K];
        for (int k = 0; k < K; ++k) qs[k] = dist_from_logits(d_logits, 0.3, 16);
        double prod = 1.0, exp_len = 0.0;
        for (int k = 0; k < K; ++k) {
            prod *= uka::spec::expected_accept(p, qs[k]);
            exp_len += prod;
        }
        std::mt19937_64 crng(999);
        long total = 0;
        const int trials = 100000;
        for (int t = 0; t < trials; ++t) {
            int n_acc = 0;
            for (int k = 0; k < K; ++k) {
                const int32_t draft = draw(qs[k], crng);
                const Verdict v = uka::spec::verify_token(
                    p.toks.data(), p.probs.data(), int(p.toks.size()),
                    draft, qs[k].toks.data(), qs[k].probs.data(),
                    int(qs[k].toks.size()), crng);
                if (!v.accepted) break;
                ++n_acc;
            }
            total += n_acc;
        }
        const double measured = double(total) / trials;
        std::printf("  K=8 chain @Td=0.3: expected accept len %.3f (analytic %.3f)\n",
                    measured, exp_len);
        expect_close(measured, exp_len, 0.05, "expected accepted length");
        // Same chain with a mismatched hot draft must accept strictly less.
        Dist qh[K];
        double prod_h = 1.0, exp_len_h = 0.0;
        for (int k = 0; k < K; ++k) {
            qh[k] = dist_from_logits(d_logits, 4.0, 16);
            prod_h *= uka::spec::expected_accept(p, qh[k]);
            exp_len_h += prod_h;
        }
        check(exp_len > exp_len_h + 0.3, "calibrated draft beats mismatched draft on E[accept len]");
        std::printf("  K=8 chain @Td=4.0: analytic accept len %.3f (calibrated wins by %.3f)\n",
                    exp_len_h, exp_len - exp_len_h);
    }
}

// =====================================================================
// 3. Greedy (--temp 0) parity with the legacy deterministic rule
// =====================================================================
void greedy_parity() {
    std::puts("[3] --temp 0 greedy parity (accept iff draft == argmax)");
    std::mt19937_64 rng(4242);
    const int V = 512;
    const int trials = 20000;
    long agree = 0;
    for (int t = 0; t < trials; ++t) {
        const auto logits = make_logits(rng, V, 3.0);
        Dist p;
        uka::spec::target_dist(logits.data(), V, 0.0f, 40, 0.95f, p);
        check(p.toks.size() == 1 && p.probs[0] == 1.0, "greedy target is a one-hot");
        const int32_t amax = p.toks[0];
        int32_t draft = amax;
        if (t % 3 != 0) draft = int32_t(rng() % uint64_t(V)); // usually a wrong token
        // Deterministic drafter (q = point mass), exactly the engine's call.
        const Verdict v = uka::spec::verify_token(
            p.toks.data(), p.probs.data(), 1, draft,
            nullptr, nullptr, 0, rng);
        const bool legacy_accept = (draft == amax);
        const int32_t legacy_tok = amax;
        if (v.accepted == legacy_accept && v.token == legacy_tok) ++agree;
    }
    check(agree == trials, "greedy verify matches legacy argmax rule bit-for-bit");
    std::printf("  %ld/%d trials identical to legacy greedy acceptance\n", agree, trials);
}

// =====================================================================
// 4. Edge cases: q(draft)=0, empty residual, underflow, duplicates
// =====================================================================
void edge_cases() {
    std::puts("[4] Edge cases");
    std::mt19937_64 rng(7);

    // p == q exactly: acceptance is 1 for every proposed token.
    {
        const auto logits = make_logits(rng, 128, 3.0);
        Dist p; uka::spec::target_dist(logits.data(), 128, 1.0f, 64, 1.0f, p);
        const Dist& q = p;
        for (int t = 0; t < 5000; ++t) {
            const int32_t draft = draw(q, rng);
            const Verdict v = uka::spec::verify_token(
                p.toks.data(), p.probs.data(), int(p.toks.size()),
                draft, q.toks.data(), q.probs.data(), int(q.toks.size()), rng);
            check(v.accepted && v.token == draft, "p == q must always accept");
        }
        // residual_sample on p == q hits the degenerate-mass fallback.
        const int32_t r = uka::spec::residual_sample(
            p.toks.data(), p.probs.data(), int(p.toks.size()),
            p.toks[0], q.toks.data(), q.probs.data(), int(q.toks.size()), rng);
        check(r == p.toks[0], "empty residual falls back to argmax");
        std::puts("  p == q: always accepts; empty residual -> argmax fallback");
    }

    // q never proposes the target argmax region (disjoint supports): drafts
    // are always rejected and outputs still come from p.
    {
        Dist p{ {10, 11},        {0.6, 0.4} };
        Dist q{ {20, 21},        {0.5, 0.5} };
        for (int t = 0; t < 5000; ++t) {
            const int32_t draft = draw(q, rng);
            const Verdict v = uka::spec::verify_token(
                p.toks.data(), p.probs.data(), 2, draft,
                q.toks.data(), q.probs.data(), 2, rng);
            check(!v.accepted, "out-of-support draft must be rejected");
            check(v.token == 10 || v.token == 11, "residual stays in p support");
        }
        std::puts("  disjoint supports: 100% rejection, residual inside p");
    }

    // Draft token listed with q = 0 explicitly but p > 0: accepted (proposal
    // never had the mass anyway -> the residual already covers it).
    {
        Dist p{ {5, 6},   {0.5, 0.5} };
        Dist q{ {6, 7},   {1.0, 0.0} }; // tok 7 carries zero mass
        const Verdict v = uka::spec::verify_token(
            p.toks.data(), p.probs.data(), 2, 5,
            q.toks.data(), q.probs.data(), 2, rng);
        check(v.accepted && v.token == 5, "q(draft)=0 with p>0 accepts");
        const Verdict v2 = uka::spec::verify_token(
            p.toks.data(), p.probs.data(), 2, 7,
            q.toks.data(), q.probs.data(), 2, rng);
        check(!v2.accepted && (v2.token == 5 || v2.token == 6),
              "p(draft)=0 always rejects into residual");
        std::puts("  q(draft)=0 / p(draft)=0 acceptance rules hold");
    }

    // Underflow: enormous negative logits produce zero-mass entries; the
    // target dist drops them and verification still works.
    {
        std::vector<float> logits = {30.f, 29.f, -1e30f, -1e30f, 28.f};
        Dist p; uka::spec::target_dist(logits.data(), 5, 1.0f, 5, 1.0f, p);
        check(p.toks.size() == 3, "underflowed logits leave the support");
        Dist q = dist_from_logits(std::vector<float>{29.f, 28.f, 27.f, 26.f, 30.f}, 1.0, 0);
        const SimResult r = simulate(p, q, 50000, 31337);
        for (const auto& kv : r.counts) {
            check(kv.first == 0 || kv.first == 1 || kv.first == 4,
                  "no underflowed token is ever emitted");
        }
        std::puts("  -1e30 logits underflow cleanly out of the support");
    }

    // Duplicated token entries inside q: mass folds before verification.
    {
        Dist p{ {1, 2},     {0.5, 0.5} };
        Dist q{ {1, 1, 2},  {0.4, 0.2, 0.4} }; // q(1)=0.6, q(2)=0.4
        const SimResult r = simulate(p, q, 60000, 555);
        const double alpha = uka::spec::expected_accept(p, q); // 0.9
        expect_close(alpha, 0.9, 1e-9, "duplicate q mass folds");
        expect_close(r.accept_rate, 0.9, 0.01, "duplicate-folded acceptance");
        std::puts("  duplicated q entries fold correctly");
    }
}

// =====================================================================
// 5. Deterministic-drafter mode (q_n == 0) reproduces the legacy stream
// =====================================================================
void deterministic_drafter_legacy() {
    std::puts("[5] Deterministic drafter (q = point mass) stays lossless");
    std::mt19937_64 rng(9);
    const auto t_logits = make_logits(rng, 256, 3.0);
    const auto d_logits = drift_logits(t_logits, rng, 1.0);
    Dist p; uka::spec::target_dist(t_logits.data(), 256, 0.85f, 64, 0.95f, p);
    // Legacy draft: argmax of the draft logits.
    const int32_t draft = int32_t(std::max_element(d_logits.begin(), d_logits.end()) - d_logits.begin());
    const double p_draft = uka::spec::mass_of(p.toks.data(), p.probs.data(),
                                              int(p.toks.size()), draft);

    const int trials = 200000;
    std::unordered_map<int32_t, int> counts;
    long acc = 0;
    for (int t = 0; t < trials; ++t) {
        const Verdict v = uka::spec::verify_token(
            p.toks.data(), p.probs.data(), int(p.toks.size()),
            draft, nullptr, nullptr, 0, rng);
        ++counts[v.token];
        acc += v.accepted ? 1 : 0;
    }
    std::unordered_map<int32_t, double> emp;
    for (const auto& kv : counts) emp[kv.first] = double(kv.second) / trials;
    const double tv = tv_distance(emp, p);
    std::printf("  deterministic draft %d: p(draft)=%.4f  accept=%.4f  TV=%.4f\n",
                draft, p_draft, double(acc) / trials, tv);
    expect_close(double(acc) / trials, p_draft, 0.008, "legacy accept rate == p(draft)");
    check(tv < 0.02, "deterministic drafter output == target");
}

} // namespace

int main() {
    output_distribution_exact();
    calibration_improves_acceptance();
    greedy_parity();
    edge_cases();
    deterministic_drafter_legacy();
    std::printf("\nALL PASS (%d checks)\n", g_checks);
    return 0;
}
