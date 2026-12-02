#include "uka/dforktree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <span>

namespace uka {

namespace {
const ExpertSet kEmptyExpertSet{};
}

// ------------------------------ SuffixPmi ----------------------------------

SuffixPmi::SuffixPmi(uint32_t vocab_hint) : vocab_(vocab_hint ? vocab_hint : 1) {}

void SuffixPmi::reset() {
    uni_.clear();
    bi_.clear();
    tri_.clear();
    uni_total_ = 0;
    prev_ = prev2_ = -1;
}

void SuffixPmi::new_context() { prev_ = prev2_ = -1; }

void SuffixPmi::add_token(int32_t tok) {
    if (tok < 0 || uint32_t(tok) >= kTokenSpace) {
        prev_ = prev2_ = -1;
        return;
    }
    ++uni_[uint32_t(tok)];
    ++uni_total_;
    if (prev_ >= 0) {
        ++bi_[key2(prev_, tok)];
        if (prev2_ >= 0) {
            TriCtx& ctx = tri_[key_ctx(prev2_, prev_)];
            ++ctx.total;
            bool found = false;
            for (auto& e : ctx.next) {
                if (e.first == tok) { ++e.second; found = true; break; }
            }
            if (!found) ctx.next.emplace_back(tok, 1u);
        }
    }
    prev2_ = prev_;
    prev_ = tok;
}

void SuffixPmi::add_tokens(const int32_t* toks, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) add_token(toks[i]);
}

uint32_t SuffixPmi::uni_count(int32_t c) const {
    if (c < 0 || uint32_t(c) >= kTokenSpace) return 0;
    auto it = uni_.find(uint32_t(c));
    return it == uni_.end() ? 0u : it->second;
}

double SuffixPmi::unigram(int32_t c) const {
    return (uni_count(c) + 1.0) / (double(uni_total_) + double(vocab_));
}

double SuffixPmi::bigram(int32_t b, int32_t c) const {
    const double pc = unigram(c);
    if (b < 0 || uint32_t(b) >= kTokenSpace || c < 0 || uint32_t(c) >= kTokenSpace)
        return pc;
    uint32_t nbc = 0;
    auto it = bi_.find(key2(b, c));
    if (it != bi_.end()) nbc = it->second;
    return (double(nbc) + kBetaBigram * pc) / (double(uni_count(b)) + kBetaBigram);
}

double SuffixPmi::trigram(int32_t a, int32_t b, int32_t c) const {
    const double pbc = bigram(b, c);
    if (a < 0 || uint32_t(a) >= kTokenSpace || b < 0 || uint32_t(b) >= kTokenSpace ||
        c < 0 || uint32_t(c) >= kTokenSpace)
        return pbc;
    const auto it = tri_.find(key_ctx(a, b));
    if (it == tri_.end()) return pbc; // unseen context -> back off
    uint32_t nabc = 0;
    for (const auto& e : it->second.next) {
        if (e.first == c) { nabc = e.second; break; }
    }
    return (double(nabc) + kBetaTrigram * pbc) /
           (double(it->second.total) + kBetaTrigram);
}

double SuffixPmi::pmi(int32_t a, int32_t b, int32_t c) const {
    if (c < 0 || uint32_t(c) >= kTokenSpace) return 0.0;
    const double t = std::log(trigram(a, b, c)) - std::log(unigram(c));
    return std::clamp(t, -kClip, kClip);
}

int32_t SuffixPmi::top_trigram_continuations(int32_t a, int32_t b,
                                             int32_t* out_toks, uint32_t* out_counts,
                                             int32_t max_n, uint32_t min_count) const {
    if (!out_toks || max_n <= 0 || a < 0 || b < 0 ||
        uint32_t(a) >= kTokenSpace || uint32_t(b) >= kTokenSpace) return 0;
    const auto it = tri_.find(key_ctx(a, b));
    if (it == tri_.end()) return 0;
    int32_t n = 0;
    auto count_of = [&](int32_t tok) {
        for (const auto& e : it->second.next)
            if (e.first == tok) return e.second;
        return 0u;
    };
    for (const auto& e : it->second.next) {
        if (e.second < min_count || e.first < 0 || uint32_t(e.first) >= kTokenSpace)
            continue;
        int32_t pos = 0;
        while (pos < n) {
            const uint32_t at_pos = out_counts ? out_counts[pos] : count_of(out_toks[pos]);
            const bool better = e.second > at_pos ||
                                (e.second == at_pos && e.first < out_toks[pos]);
            if (better) break;
            ++pos;
        }
        if (pos >= max_n) continue;
        const int32_t lim = std::min(n, max_n - 1);
        for (int32_t i = lim; i > pos; --i) {
            out_toks[i] = out_toks[i - 1];
            if (out_counts) out_counts[i] = out_counts[i - 1];
        }
        out_toks[pos] = e.first;
        if (out_counts) out_counts[pos] = e.second;
        if (n < max_n) ++n;
    }
    return n;
}

std::size_t SuffixPmi::trigram_entries() const {
    std::size_t n = 0;
    for (const auto& e : tri_) n += e.second.next.size();
    return n;
}

// Binary layout (little-endian, host order):
//   magic[8] "UKAPMI01" | u32 version | u32 vocab_hint | u64 uni_total
//   u32 n_uni  : (u32 tok, u32 count) *
//   u32 n_bi   : (u64 key, u32 count) *
//   u32 n_ctx  : (u64 key, u64 total, u32 n_next, (u32 tok, u32 count)*) *
namespace {
constexpr char kPmiMagic[8] = {'U', 'K', 'A', 'P', 'M', 'I', '0', '1'};
constexpr uint32_t kPmiVersion = 1;

template <typename T> bool wr(FILE* f, T v) {
    return std::fwrite(&v, sizeof(T), 1, f) == 1;
}
template <typename T> bool rd(FILE* f, T& v) {
    return std::fread(&v, sizeof(T), 1, f) == 1;
}
} // namespace

bool SuffixPmi::save(const char* path) const {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    bool ok = std::fwrite(kPmiMagic, 1, 8, f) == 8 &&
              wr(f, kPmiVersion) && wr(f, vocab_) && wr(f, uni_total_);
    if (ok) {
        ok = wr(f, uint32_t(uni_.size()));
        for (const auto& e : uni_)
            ok = ok && wr(f, e.first) && wr(f, e.second);
    }
    if (ok) {
        ok = wr(f, uint32_t(bi_.size()));
        for (const auto& e : bi_)
            ok = ok && wr(f, e.first) && wr(f, e.second);
    }
    if (ok) {
        ok = wr(f, uint32_t(tri_.size()));
        for (const auto& e : tri_) {
            ok = ok && wr(f, e.first) && wr(f, e.second.total) &&
                 wr(f, uint32_t(e.second.next.size()));
            for (const auto& nx : e.second.next)
                ok = ok && wr(f, nx.first) && wr(f, nx.second);
        }
    }
    ok = std::fclose(f) == 0 && ok;
    return ok;
}

bool SuffixPmi::load(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    SuffixPmi tmp(vocab_);
    char magic[8];
    uint32_t ver = 0;
    bool ok = std::fread(magic, 1, 8, f) == 8 &&
              std::memcmp(magic, kPmiMagic, 8) == 0 && rd(f, ver) &&
              ver == kPmiVersion && rd(f, tmp.vocab_) && rd(f, tmp.uni_total_);
    uint32_t n_uni = 0, n_bi = 0, n_ctx = 0;
    ok = ok && rd(f, n_uni);
    for (uint32_t i = 0; ok && i < n_uni; ++i) {
        uint32_t tok = 0, cnt = 0;
        ok = rd(f, tok) && rd(f, cnt) && tok < kTokenSpace;
        if (ok) tmp.uni_[tok] = cnt;
    }
    ok = ok && rd(f, n_bi);
    for (uint32_t i = 0; ok && i < n_bi; ++i) {
        uint64_t key = 0; uint32_t cnt = 0;
        ok = rd(f, key) && rd(f, cnt);
        if (ok) tmp.bi_[key] = cnt;
    }
    ok = ok && rd(f, n_ctx);
    for (uint32_t i = 0; ok && i < n_ctx; ++i) {
        uint64_t key = 0, total = 0; uint32_t nx = 0;
        ok = rd(f, key) && rd(f, total) && rd(f, nx);
        TriCtx ctx;
        ctx.total = total;
        for (uint32_t j = 0; ok && j < nx; ++j) {
            uint32_t tok = 0, cnt = 0;
            ok = rd(f, tok) && rd(f, cnt) && tok < kTokenSpace;
            if (ok) ctx.next.emplace_back(int32_t(tok), cnt);
        }
        if (ok) tmp.tri_[key] = std::move(ctx);
    }
    std::fclose(f);
    if (!ok) return false;
    *this = std::move(tmp);
    return true;
}

// --------------------------- DForkTreeBuilder ------------------------------

namespace {

bool env_truthy(const char* v, bool fallback) {
    if (!v) return fallback;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 &&
           std::strcmp(v, "false") != 0;
}

int32_t env_int(const char* name, int32_t fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    return end == v ? fallback : static_cast<int32_t>(x);
}

float env_float(const char* name, float fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    const float x = std::strtof(v, &end);
    return end == v ? fallback : x;
}

} // namespace

JpGraftParams JpGraftParams::from_env() {
    JpGraftParams p;
    p.enabled = env_truthy(std::getenv("UKA_TREE_JP_GRAFT"), false);
    p.dynamic_trigram = env_truthy(std::getenv("UKA_TREE_JP_GRAFT_DYNAMIC"), true);
    p.static_suffix = env_truthy(std::getenv("UKA_TREE_JP_GRAFT_STATIC"), true);
    p.width = std::clamp(env_int("UKA_TREE_JP_GRAFT_WIDTH", p.width), 0, 4);
    p.max_per_tree = std::clamp(env_int("UKA_TREE_JP_GRAFT_MAX_NODES", p.max_per_tree), 0, 16);
    p.min_count = static_cast<uint32_t>(
        std::clamp(env_int("UKA_TREE_JP_GRAFT_MIN_COUNT", static_cast<int32_t>(p.min_count)),
                   1, 1000000));
    p.qscale = std::clamp(env_float("UKA_TREE_JP_GRAFT_QSCALE", p.qscale), 0.0f, 1.0f);
    p.static_qscale = std::clamp(env_float("UKA_TREE_JP_GRAFT_STATIC_QSCALE", p.static_qscale),
                                 0.0f, 1.0f);
    p.static_trigger = std::clamp(env_float("UKA_TREE_JP_GRAFT_STATIC_TRIGGER", p.static_trigger),
                                  0.0f, 1.0f);
    p.max_table = std::clamp(env_int("UKA_TREE_JP_GRAFT_TABLE_SIZE", p.max_table), 0, 512);
    if (const char* ids = std::getenv("UKA_TREE_JP_GRAFT_SUFFIX_IDS")) {
        const char* s = ids;
        while (*s && static_cast<int32_t>(p.suffix_tokens.size()) < p.max_table) {
            char* end = nullptr;
            const long tok = std::strtol(s, &end, 10);
            if (end == s) break;
            if (tok >= 0 && tok < static_cast<long>(SuffixPmi::kTokenSpace))
                p.suffix_tokens.push_back(static_cast<int32_t>(tok));
            s = *end == ',' || *end == ':' ? end + 1 : end;
            if (end == s) break;
        }
    }
    return p;
}

DForkTreeBuilder::DForkTreeBuilder(DForkTreeParams params) : params_(params) {
    params_.max_nodes  = std::clamp(params_.max_nodes, 0, kMaxTreeNodes - 1);
    params_.beam_width = std::clamp(params_.beam_width, 1, kMaxTreeNodes - 1);
    params_.jp_graft.width = std::clamp(params_.jp_graft.width, 0, 4);
    params_.jp_graft.max_per_tree = std::clamp(params_.jp_graft.max_per_tree, 0, 16);
    params_.jp_graft.qscale = std::clamp(params_.jp_graft.qscale, 0.0f, 1.0f);
    params_.jp_graft.static_qscale = std::clamp(params_.jp_graft.static_qscale, 0.0f, 1.0f);
    params_.jp_graft.static_trigger = std::clamp(params_.jp_graft.static_trigger, 0.0f, 1.0f);
}

double DForkTreeBuilder::corrected_prob(const DForkCands& cl, int32_t idx,
                                        int32_t a, int32_t b, double lambda) const {
    double sum = 0.0;
    const int32_t m = std::min(cl.n, int32_t(kMaxBranch));
    for (int32_t j = 0; j < m; ++j) sum += cl.probs[j] > 0.0f ? double(cl.probs[j]) : 0.0;
    const double rho = std::max(0.0, 1.0 - sum); // kept as one neutral class
    double den = rho;
    for (int32_t j = 0; j < m; ++j) {
        if (cl.probs[j] <= 0.0f) continue;
        den += double(cl.probs[j]) *
               std::exp(lambda * pmi_.pmi(a, b, cl.toks[j]));
    }
    return double(cl.probs[idx]) *
           std::exp(lambda * pmi_.pmi(a, b, cl.toks[idx])) / den;
}

int32_t DForkTreeBuilder::build(int32_t anchor_id, int32_t base_pos,
                                const DForkCands* cands, int32_t n_positions,
                                TreeSpec& out, double* selector_reach) const {
    if (selector_reach) *selector_reach = 0.0;
    out = TreeSpec{};
    out.n_nodes = 1;
    out.base_pos = base_pos;
    out.tokens[0] = anchor_id;
    out.parent[0] = -1;
    out.ancestor_mask[0] = 1u;
    out.position_ids[0] = base_pos;
    out.path_indices[0] = 0;
    for (int32_t j = 0; j < kTreeConvTaps - 1; ++j)
        out.conv_src[0][j] = j - (kTreeConvTaps - 1); // -3, -2, -1
    out.conv_src[0][kTreeConvTaps - 1] = 0;
    out.valid_mask = out.leaf_mask = out.spine_mask = 1u;

    nodes_.clear();
    nodes_.push_back({anchor_id, -1, 0, 0, 0.0f, true});
    jp_stats_ = JpGraftStats{};
    const bool jp = params_.jp_graft.active();
    const bool ea = params_.lambda_expert > 0.0f;
    ea_union_.clear();
    if (ea) ea_union_.push_back(expert_base_);
    if (!cands || n_positions <= 0 || params_.max_nodes <= 0) return 1;

    const int32_t W = params_.beam_width;
    const int32_t B = params_.max_nodes;
    const int32_t lmax = params_.max_forks;
    nodes_.reserve(1 + size_t(n_positions) * size_t(W));
    if (ea) ea_union_.reserve(1 + size_t(n_positions) * size_t(W));

    const bool selector = params_.selector_gamma > 0.0 && cands[0].selector_edges;
    const auto higher_score = [&](int32_t x, int32_t y) {
        if (selector && !ea && nodes_[x].log_reach != nodes_[y].log_reach)
            return nodes_[x].log_reach > nodes_[y].log_reach;
        return nodes_[x].score > nodes_[y].score ||
               (nodes_[x].score == nodes_[y].score && x < y);
    };
    const auto expand = [&](int32_t d, std::span<const int32_t> parents,
                            std::vector<int32_t>& children) {
        const DForkCands& cl = cands[d];
        // candidates ranked by marginal prob desc; rank 0 = top-1 = spine token
        int32_t ord[kMaxBranch];
        int32_t m = 0;
        for (int32_t j = 0; j < cl.n && j < kMaxBranch; ++j) {
            if (cl.probs[j] > 0.0f) ord[m++] = j;
        }
        if (m == 0) return;
        for (int32_t i = 1; i < m; ++i) { // stable insertion sort
            const int32_t v = ord[i];
            int32_t k = i;
            while (k > 0 && cl.probs[ord[k - 1]] < cl.probs[v]) {
                ord[k] = ord[k - 1];
                --k;
            }
            ord[k] = v;
        }
        double rho = 1.0;
        for (int32_t j = 0; j < cl.n && j < kMaxBranch; ++j)
            rho -= cl.probs[j] > 0.0f ? double(cl.probs[j]) : 0.0;
        rho = std::max(rho, 0.0);

        for (const int32_t p : parents) {
            // Copy parent fields: nodes_ may reallocate while children append.
            const int32_t p_parent = nodes_[p].parent;
            const int32_t p_forks  = nodes_[p].forks;
            const bool    p_spine  = nodes_[p].spine;
            const float   p_score  = nodes_[p].score;
            const int32_t a = p_parent >= 0 ? nodes_[p_parent].token : -1;
            const int32_t b = nodes_[p].token;
            const double lam = p_spine ? params_.lambda_spine : params_.lambda_fork;
            // Copy the path union: ea_union_ may reallocate as children append.
            ExpertSet p_union;
            if (ea) p_union = ea_union_[p];

            double lq[kMaxBranch];
            double min_lq = 0.0;
            int32_t jtop = -1;
            if (selector) {
                const float* edges = cl.selector_edges
                    ? cl.selector_edges + nodes_[p].slot * kMaxBranch : nullptr;
                const double log_tail = std::log(rho);
                double max_log = log_tail;
                for (int32_t jj = 0; jj < m; ++jj) {
                    const int32_t j = ord[jj];
                    const double delta = edges ? params_.selector_gamma * edges[j] : 0.0;
                    lq[j] = std::log(double(cl.probs[j])) + delta;
                    if (d > 0) lq[j] += lam * pmi_.pmi(a, b, cl.toks[j]);
                    if (jtop < 0 || lq[j] > lq[jtop]) jtop = j;
                    max_log = std::max(max_log, lq[j]);
                }
                double den = std::exp(log_tail - max_log);
                for (int32_t jj = 0; jj < m; ++jj)
                    den += std::exp(lq[ord[jj]] - max_log);
                const double log_den_shifted = std::log(den);
                for (int32_t jj = 0; jj < m; ++jj) {
                    const int32_t j = ord[jj];
                    lq[j] = (lq[j] - max_log) - log_den_shifted;
                }
            } else if (d == 0) {
                for (int32_t jj = 0; jj < m; ++jj) {
                    const int32_t j = ord[jj];
                    lq[j] = std::log(double(cl.probs[j])); // first pos: q~ = q
                    if (jtop < 0 || lq[j] > lq[jtop]) jtop = j;
                    if (jj == 0 || lq[j] < min_lq) min_lq = lq[j];
                }
            } else {
                double den = rho;
                double w[kMaxBranch];
                for (int32_t jj = 0; jj < m; ++jj) {
                    const int32_t j = ord[jj];
                    const double t = pmi_.pmi(a, b, cl.toks[j]);
                    w[j] = t == 0.0 ? 1.0 : std::exp(lam * t);
                    den += double(cl.probs[j]) * w[j];
                }
                const double log_den = std::log(den);
                for (int32_t jj = 0; jj < m; ++jj) {
                    const int32_t j = ord[jj];
                    lq[j] = std::log(double(cl.probs[j])) + std::log(w[j]) - log_den;
                    if (jtop < 0 || lq[j] > lq[jtop]) jtop = j;
                    if (jj == 0 || lq[j] < min_lq) min_lq = lq[j];
                }
            }

            const double parent_log_reach = nodes_[p].log_reach;
            for (int32_t jj = 0; jj < m; ++jj) {
                const int32_t j = ord[jj];
                const int32_t forks = p_forks + (j == jtop ? 0 : 1);
                if (forks > lmax) continue;
                float ea_cost = 0.0f;
                if (ea) {
                    const ExpertSet& es = cl.experts ? cl.experts[j] : kEmptyExpertSet;
                    ea_cost = float(expert_cost_.marginal_cost(es, p_union));
                    ExpertSet u = p_union;
                    u.or_inplace(es);
                    ea_union_.push_back(u);
                }
                const int32_t idx = int32_t(nodes_.size());
                nodes_.push_back({cl.toks[j], p, d + 1, forks,
                                  p_score + float(lq[j]) - params_.lambda_expert * ea_cost,
                                  p_spine && jj == 0, ea_cost, j,
                                  selector ? parent_log_reach + lq[j] : 0.0});
                children.push_back(idx);
            }

            if (jp && !p_spine && a >= 0 &&
                jp_stats_.injected < uint64_t(params_.jp_graft.max_per_tree)) {
                ++jp_stats_.parents_considered;
                constexpr int32_t kMaxGraftWidth = 4;
                int32_t inj_toks[kMaxGraftWidth] = {};
                bool    inj_static[kMaxGraftWidth] = {};
                int32_t n_inj = 0;
                const int32_t remaining =
                    params_.jp_graft.max_per_tree - static_cast<int32_t>(jp_stats_.injected);
                const int32_t width = std::min({params_.jp_graft.width, kMaxGraftWidth, remaining});
                auto listed = [&](int32_t tok) {
                    for (int32_t j = 0; j < cl.n && j < kMaxBranch; ++j)
                        if (cl.toks[j] == tok) return true;
                    for (int32_t j = 0; j < n_inj; ++j)
                        if (inj_toks[j] == tok) return true;
                    return false;
                };
                auto append_novel = [&](int32_t tok, bool is_static) {
                    if (n_inj >= width || tok < 0 || uint32_t(tok) >= SuffixPmi::kTokenSpace)
                        return;
                    if (listed(tok)) {
                        ++jp_stats_.deduped;
                        return;
                    }
                    inj_toks[n_inj] = tok;
                    inj_static[n_inj] = is_static;
                    ++n_inj;
                    if (is_static) ++jp_stats_.static_hits;
                    else ++jp_stats_.dynamic_hits;
                };

                if (params_.jp_graft.dynamic_trigram) {
                    int32_t tt[kMaxGraftWidth] = {};
                    uint32_t tc[kMaxGraftWidth] = {};
                    const int32_t nt = pmi_.top_trigram_continuations(
                        a, b, tt, tc, kMaxGraftWidth, params_.jp_graft.min_count);
                    for (int32_t i = 0; i < nt; ++i) append_novel(tt[i], false);
                }
                const float top_q = cl.probs[ord[0]];
                if (params_.jp_graft.static_suffix && params_.jp_graft.static_qscale > 0.0f &&
                    n_inj < width && top_q < params_.jp_graft.static_trigger) {
                    for (const int32_t tok : params_.jp_graft.suffix_tokens) {
                        if (n_inj >= width) break;
                        append_novel(tok, true);
                    }
                }

                if (n_inj > 0) {
                    // Use the weakest corrected listed child as the ceiling, not the
                    // raw marginal: PMI renormalization can otherwise let a graft
                    // outrank an existing model candidate under the same parent.
                    const float weakest_q = std::max(float(std::exp(min_lq)), 1e-12f);
                    const float dyn_q = std::min(0.999999f, weakest_q * params_.jp_graft.qscale);
                    const float stat_q = std::min(dyn_q, dyn_q * params_.jp_graft.static_qscale);
                    for (int32_t i = 0; i < n_inj; ++i) {
                        if (p_forks + 1 > lmax) break;
                        if (ea) ea_union_.push_back(p_union);
                        const float q = inj_static[i] ? stat_q : dyn_q;
                        const int32_t idx = int32_t(nodes_.size());
                        nodes_.push_back({inj_toks[i], p, d + 1, p_forks + 1,
                                          p_score + float(std::log(double(q))), false, 0.0f});
                        next_beam.push_back(idx);
                        ++jp_stats_.injected;
                    }
                }
            }
        }
    };

    std::vector<int32_t> sel{0};
    sel.reserve(size_t(B) + 1);
    if (selector) {
        // An ancestor's reach cannot be smaller than its child's. Expand
        // a prefix only when it wins a slot, and queue its children once.
        const auto lower_score = [&](int32_t x, int32_t y) { return higher_score(y, x); };
        std::vector<int32_t> frontier;
        frontier.reserve(size_t(B) * kMaxBranch);
        int32_t prefix = 0;
        while (int32_t(sel.size()) <= B) {
            const int32_t d = nodes_[prefix].depth;
            if (d < n_positions) {
                const size_t old_size = frontier.size();
                expand(d, std::span(&prefix, 1), frontier);
                for (size_t i = old_size; i < frontier.size(); ++i)
                    std::push_heap(frontier.begin(), frontier.begin() + i + 1, lower_score);
            }
            if (frontier.empty()) break;
            std::pop_heap(frontier.begin(), frontier.end(), lower_score);
            prefix = frontier.back();
            frontier.pop_back();
            sel.push_back(prefix);
            if (selector_reach) *selector_reach += std::exp(nodes_[prefix].log_reach);
        }
    } else {
        std::vector<int32_t> beam{0}, next_beam;
        for (int32_t d = 0; d < n_positions && !beam.empty(); ++d) {
            next_beam.clear();
            expand(d, beam, next_beam);
            std::sort(next_beam.begin(), next_beam.end(), higher_score);
            if (int32_t(next_beam.size()) > W) next_beam.resize(size_t(W));
            beam = next_beam;
        }

        // A node's score cannot exceed its parent's. Index order breaks
        // ties, ensuring every parent is processed before its children.
        std::vector<int32_t> order(nodes_.size() - 1);
        std::iota(order.begin(), order.end(), 1);
        std::sort(order.begin(), order.end(), higher_score);
        std::vector<char> picked(nodes_.size(), 0);
        picked[0] = 1;
        for (const int32_t idx : order) {
            if (int32_t(sel.size()) > B) break;
            if (picked[nodes_[idx].parent]) {
                picked[idx] = 1;
                sel.push_back(idx);
            }
        }
    }
    // Emit sorted by depth (parents strictly before children); sel was built in
    // (score desc, index asc) order, so the depth-major order is stable.
    std::stable_sort(sel.begin(), sel.end(), [&](int32_t x, int32_t y) {
        return nodes_[x].depth < nodes_[y].depth;
    });

    std::vector<int32_t> remap(nodes_.size(), -1);
    const int32_t n = int32_t(sel.size());
    out.n_nodes = n;
    out.valid_mask = n == kMaxTreeNodes ? 0xffffffffu : ((1u << n) - 1u);
    for (int32_t i = 0; i < n; ++i) {
        const NodeInfo& nd = nodes_[sel[i]];
        remap[sel[i]] = i;
        out.tokens[i] = nd.token;
        out.depth[i] = nd.depth;
        out.score[i] = nd.score;
        out.parent[i] = nd.parent < 0 ? -1 : remap[nd.parent];
        out.position_ids[i] = base_pos + nd.depth;
        if (nd.spine) out.spine_mask |= 1u << i;
        if (nd.depth > out.max_depth) out.max_depth = nd.depth;
        if (i > 0) out.ancestor_mask[i] = out.ancestor_mask[out.parent[i]] | (1u << i);
        for (int32_t j = 0; j < kTreeConvTaps - 1; ++j) {
            const int32_t want_depth = nd.depth - (kTreeConvTaps - 1 - j);
            if (want_depth >= 0) {
                int32_t anc = i; // walk back to the ancestor at want_depth
                for (int32_t h = nd.depth; h > want_depth; --h) anc = out.parent[anc];
                out.conv_src[i][j] = anc;
            } else {
                out.conv_src[i][j] = want_depth; // negative: base_pos + v
            }
        }
        out.conv_src[i][kTreeConvTaps - 1] = i;
    }
    out.leaf_mask = out.valid_mask;
    for (int32_t i = 1; i < n; ++i) out.leaf_mask &= ~(1u << out.parent[i]);

    // DFS pre-order serialization for sequential state replay.
    std::vector<int32_t> children[kMaxTreeNodes];
    for (int32_t i = 1; i < n; ++i) children[out.parent[i]].push_back(i);
    std::vector<int32_t> stack{0};
    int32_t r = 0;
    while (!stack.empty()) {
        const int32_t u = stack.back();
        stack.pop_back();
        out.path_indices[r++] = u;
        for (int32_t k = int32_t(children[u].size()) - 1; k >= 0; --k)
            stack.push_back(children[u][k]);
    }
    return n;
}

} // namespace uka
