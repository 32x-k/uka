#include "uka/ngram_branch.hpp"

#include "uka/env_flags.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <vector>

namespace uka {
namespace {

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

struct NodeRec {
    int32_t original = 0;
    int32_t token = 0;
    int32_t parent = -1;
    int32_t depth = 0;
    float score = 0.0f;
    bool spine = false;
};

bool rebuild_tree_spec(TreeSpec& out) {
    const int32_t n = out.n_nodes;
    if (n < 1 || n > kMaxTreeNodes) return false;
    std::array<NodeRec, kMaxTreeNodes> recs{};
    for (int32_t i = 0; i < n; ++i) {
        recs[i] = NodeRec{i, out.tokens[i], out.parent[i], out.depth[i], out.score[i],
                          (out.spine_mask & (1u << i)) != 0};
    }
    std::stable_sort(recs.begin(), recs.begin() + n, [](const NodeRec& x, const NodeRec& y) {
        if (x.depth != y.depth) return x.depth < y.depth;
        if (x.score != y.score) return x.score > y.score;
        return x.original < y.original;
    });

    const int32_t base_pos = out.base_pos;
    std::array<int32_t, kMaxTreeNodes> remap{};
    remap.fill(-1);
    out = TreeSpec{};
    out.n_nodes = n;
    out.base_pos = base_pos;
    out.valid_mask = n == kMaxTreeNodes ? 0xffffffffu : ((1u << n) - 1u);
    for (int32_t i = 0; i < n; ++i) remap[recs[i].original] = i;

    for (int32_t i = 0; i < n; ++i) {
        const NodeRec& nd = recs[i];
        out.tokens[i] = nd.token;
        out.depth[i] = nd.depth;
        out.score[i] = nd.score;
        out.parent[i] = nd.parent < 0 ? -1 : remap[nd.parent];
        out.position_ids[i] = out.base_pos + nd.depth;
        if (nd.spine) out.spine_mask |= 1u << i;
        if (nd.depth > out.max_depth) out.max_depth = nd.depth;
        out.ancestor_mask[i] = i == 0 ? 1u : (out.ancestor_mask[out.parent[i]] | (1u << i));
        for (int32_t j = 0; j < kTreeConvTaps - 1; ++j) {
            const int32_t want_depth = nd.depth - (kTreeConvTaps - 1 - j);
            if (want_depth >= 0) {
                int32_t anc = i;
                for (int32_t h = nd.depth; h > want_depth; --h) anc = out.parent[anc];
                out.conv_src[i][j] = anc;
            } else {
                out.conv_src[i][j] = want_depth;
            }
        }
        out.conv_src[i][kTreeConvTaps - 1] = i;
    }
    out.leaf_mask = out.valid_mask;
    for (int32_t i = 1; i < n; ++i) out.leaf_mask &= ~(1u << out.parent[i]);

    std::array<std::array<int32_t, kMaxTreeNodes>, kMaxTreeNodes> children{};
    std::array<int32_t, kMaxTreeNodes> child_count{};
    for (int32_t i = 1; i < n; ++i)
        children[out.parent[i]][child_count[out.parent[i]]++] = i;
    std::array<int32_t, kMaxTreeNodes> stack{};
    int32_t n_stack = 0;
    stack[n_stack++] = 0;
    int32_t rank = 0;
    while (n_stack > 0) {
        const int32_t u = stack[--n_stack];
        out.path_indices[rank++] = u;
        for (int32_t k = child_count[u] - 1; k >= 0; --k) stack[n_stack++] = children[u][k];
    }
    return rank == n && tree_spec_validate(out);
}

struct EditNode {
    int32_t token = 0;
    int32_t parent = -1;
    int32_t depth = 0;
    float score = 0.0f;
    bool spine = false;
    bool protect = false;
};

struct EditTree {
    int32_t base_pos = 0;
    std::vector<EditNode> nodes;
};

EditTree edit_tree_from_spec(const TreeSpec& spec) {
    EditTree out;
    out.base_pos = spec.base_pos;
    out.nodes.reserve(static_cast<size_t>(spec.n_nodes));
    for (int32_t i = 0; i < spec.n_nodes; ++i) {
        out.nodes.push_back(EditNode{spec.tokens[i], spec.parent[i], spec.depth[i],
                                     spec.score[i], (spec.spine_mask & (1u << i)) != 0, false});
    }
    return out;
}

bool emit_edit_tree(const EditTree& edit, TreeSpec& out) {
    if (edit.nodes.empty() || edit.nodes.size() > static_cast<size_t>(kNgramBranchMaxTreeNodes))
        return false;
    out = TreeSpec{};
    out.n_nodes = static_cast<int32_t>(edit.nodes.size());
    out.base_pos = edit.base_pos;
    for (size_t i = 0; i < edit.nodes.size(); ++i) {
        out.tokens[i] = edit.nodes[i].token;
        out.parent[i] = edit.nodes[i].parent;
        out.depth[i] = edit.nodes[i].depth;
        out.score[i] = edit.nodes[i].score;
        if (edit.nodes[i].spine) out.spine_mask |= 1u << i;
    }
    return rebuild_tree_spec(out);
}

int32_t edit_find_child(const EditTree& edit, int32_t parent, int32_t token) {
    for (int32_t i = 1; i < static_cast<int32_t>(edit.nodes.size()); ++i)
        if (edit.nodes[i].parent == parent && edit.nodes[i].token == token) return i;
    return -1;
}

bool edit_is_leaf(const EditTree& edit, int32_t node) {
    for (int32_t i = 1; i < static_cast<int32_t>(edit.nodes.size()); ++i)
        if (edit.nodes[i].parent == node) return false;
    return true;
}

void edit_remove_leaf(EditTree& edit, int32_t node) {
    edit.nodes.erase(edit.nodes.begin() + node);
    for (auto& nd : edit.nodes)
        if (nd.parent > node) --nd.parent;
}

int32_t edit_weakest_unprotected_leaf(const EditTree& edit) {
    int32_t victim = -1;
    for (int32_t i = 1; i < static_cast<int32_t>(edit.nodes.size()); ++i) {
        const EditNode& nd = edit.nodes[i];
        if (nd.protect || !edit_is_leaf(edit, i)) continue;
        if (victim < 0 || nd.score < edit.nodes[victim].score ||
            (nd.score == edit.nodes[victim].score && nd.depth > edit.nodes[victim].depth) ||
            (nd.score == edit.nodes[victim].score && nd.depth == edit.nodes[victim].depth && i > victim)) {
            victim = i;
        }
    }
    return victim;
}

std::vector<int32_t> edit_root_children_by_score(const EditTree& edit) {
    std::vector<int32_t> out;
    for (int32_t i = 1; i < static_cast<int32_t>(edit.nodes.size()); ++i)
        if (edit.nodes[i].parent == 0) out.push_back(i);
    std::stable_sort(out.begin(), out.end(), [&](int32_t x, int32_t y) {
        if (edit.nodes[x].score != edit.nodes[y].score)
            return edit.nodes[x].score > edit.nodes[y].score;
        return x < y;
    });
    return out;
}

float ngram_v2_probability(int32_t match_len) {
    return match_len >= 6 ? 0.88f : 0.75f;
}

bool inject_mode_a(EditTree& edit, const NgramBranchLookup& lookup,
                   NgramBranchInjectionStats& stats, int32_t node_cap) {
    const int32_t cap = std::clamp(node_cap, 1, kNgramBranchMaxTreeNodes);
    const int32_t target_len = std::min({lookup.chain_len, kNgramBranchMaxChain, cap - 1});
    if (target_len <= 0 || edit.nodes.empty()) return false;

    const int32_t c0 = lookup.chain[0].token;
    const auto root_children = edit_root_children_by_score(edit);
    int32_t anchor = -1;
    for (size_t rank = 0; rank < root_children.size() && rank < 2; ++rank) {
        if (edit.nodes[root_children[rank]].token == c0) {
            anchor = root_children[rank];
            break;
        }
    }
    if (anchor < 0) return false;

    edit.nodes[0].protect = true;
    edit.nodes[anchor].protect = true;
    std::array<int32_t, kNgramBranchMaxChain> chain_idx{};
    chain_idx.fill(-1);
    chain_idx[0] = anchor;
    int32_t parent = anchor;
    int32_t start = 1;
    int32_t merged = 1;
    for (; start < target_len; ++start) {
        const int32_t child = edit_find_child(edit, parent, lookup.chain[start].token);
        if (child < 0) break;
        edit.nodes[child].protect = true;
        chain_idx[start] = child;
        parent = child;
        ++merged;
    }

    const int32_t needed = target_len - start;
    int32_t pruned = 0;
    while (static_cast<int32_t>(edit.nodes.size()) + needed > cap) {
        const int32_t victim = edit_weakest_unprotected_leaf(edit);
        if (victim < 0) return false;
        edit_remove_leaf(edit, victim);
        for (int32_t& idx : chain_idx)
            if (idx > victim) --idx;
        ++pruned;
    }

    int32_t appended = 0;
    parent = chain_idx[start - 1];
    for (int32_t pos = start; pos < target_len; ++pos) {
        EditNode nd;
        nd.token = lookup.chain[pos].token;
        nd.parent = parent;
        nd.depth = edit.nodes[parent].depth + 1;
        nd.score = -std::numeric_limits<float>::infinity();
        nd.spine = false;
        nd.protect = true;
        edit.nodes.push_back(nd);
        parent = static_cast<int32_t>(edit.nodes.size()) - 1;
        chain_idx[pos] = parent;
        ++appended;
    }

    const float logp = std::log(ngram_v2_probability(lookup.match_len));
    for (int32_t pos = 0; pos < target_len; ++pos) {
        const int32_t idx = chain_idx[pos];
        if (idx < 0) return false;
        const float chain_score = static_cast<float>(pos + 1) * logp;
        edit.nodes[idx].score = std::max(edit.nodes[idx].score, chain_score);
    }

    stats.mode = 1;
    stats.chain_nodes = target_len;
    stats.merged += merged;
    stats.appended += appended;
    stats.replaced += pruned;
    stats.injected += appended;
    return true;
}

bool inject_mode_b(EditTree& edit, const NgramBranchLookup& lookup,
                   NgramBranchInjectionStats& stats, int32_t node_cap) {
    const int32_t cap = std::clamp(node_cap, 1, kNgramBranchMaxTreeNodes);
    if (cap < kNgramBranchMaxTreeNodes || edit.nodes.empty()) return false;
    const int32_t target_len = std::min({lookup.chain_len, 4, kNgramBranchMaxChain});
    if (target_len <= 0) return false;
    const int32_t keep_draft_nodes = cap - 1 - target_len;
    if (keep_draft_nodes < 0) return false;

    const EditTree source = edit;
    std::vector<int32_t> selected(source.nodes.size(), -1);
    EditTree out;
    out.base_pos = source.base_pos;
    out.nodes.reserve(static_cast<size_t>(cap));
    out.nodes.push_back(source.nodes[0]);
    out.nodes[0].protect = true;
    selected[0] = 0;

    for (int32_t count = 0; count < keep_draft_nodes; ++count) {
        int32_t best = -1;
        for (int32_t i = 1; i < static_cast<int32_t>(source.nodes.size()); ++i) {
            if (selected[i] >= 0 || selected[source.nodes[i].parent] < 0) continue;
            if (best < 0 || source.nodes[i].score > source.nodes[best].score ||
                (source.nodes[i].score == source.nodes[best].score && i < best)) {
                best = i;
            }
        }
        if (best < 0) break;
        EditNode nd = source.nodes[best];
        nd.parent = selected[nd.parent];
        nd.protect = false;
        selected[best] = static_cast<int32_t>(out.nodes.size());
        out.nodes.push_back(nd);
    }

    std::array<int32_t, 4> chain_idx{};
    chain_idx.fill(-1);
    int32_t parent = 0;
    int32_t merged = 0;
    int32_t appended = 0;
    for (int32_t pos = 0; pos < target_len; ++pos) {
        const int32_t token = lookup.chain[pos].token;
        int32_t child = edit_find_child(out, parent, token);
        if (child >= 0) {
            ++merged;
        } else {
            EditNode nd;
            nd.token = token;
            nd.parent = parent;
            nd.depth = out.nodes[parent].depth + 1;
            nd.score = -std::numeric_limits<float>::infinity();
            nd.spine = false;
            nd.protect = true;
            out.nodes.push_back(nd);
            child = static_cast<int32_t>(out.nodes.size()) - 1;
            ++appended;
        }
        out.nodes[child].protect = true;
        chain_idx[pos] = child;
        parent = child;
    }

    const float logp = std::log(ngram_v2_probability(lookup.match_len));
    for (int32_t pos = 0; pos < target_len; ++pos) {
        const int32_t idx = chain_idx[pos];
        const float chain_score = static_cast<float>(pos + 1) * logp;
        out.nodes[idx].score = std::max(out.nodes[idx].score, chain_score);
    }

    stats.mode = 2;
    stats.chain_nodes = target_len;
    stats.merged += merged;
    stats.appended += appended;
    stats.replaced += static_cast<int32_t>(source.nodes.size()) -
                      (static_cast<int32_t>(out.nodes.size()) - appended);
    stats.injected += appended;
    edit = std::move(out);
    return true;
}

bool ngram_branch_inject_v2(TreeSpec& spec, const NgramBranchLookup& lookup,
                            const NgramBranchParams& params,
                            NgramBranchInjectionStats& stats, int32_t node_cap) {
    if (!ngram_branch_v2_triggered(lookup, params) || spec.n_nodes < 1 ||
        spec.n_nodes > kNgramBranchMaxTreeNodes) {
        return false;
    }
    EditTree edit = edit_tree_from_spec(spec);
    bool ok = inject_mode_a(edit, lookup, stats, node_cap);
    if (!ok && lookup.match_len >= params.split_match)
        ok = inject_mode_b(edit, lookup, stats, node_cap);
    if (!ok) return false;
    TreeSpec work;
    if (!emit_edit_tree(edit, work)) return false;
    spec = work;
    return true;
}

} // namespace

NgramBranchParams NgramBranchParams::from_env() {
    NgramBranchParams p;
    p.v2 = std::getenv("UKA_NGRAM_V2") != nullptr &&
           env_flag_default_on(std::getenv("UKA_NGRAM_V2"));
    p.enabled = (std::getenv("UKA_NGRAM_BRANCH") != nullptr &&
                 env_flag_default_on(std::getenv("UKA_NGRAM_BRANCH"))) || p.v2;
    if (p.v2 && !std::getenv("UKA_NGRAM_MIN_MATCH")) p.min_match = 5;
    p.min_match = std::clamp(env_int("UKA_NGRAM_MIN_MATCH", p.min_match),
                             1, NgramBranchIndex::kMaxOrder);
    p.max_nodes = std::clamp(env_int("UKA_NGRAM_MAX_NODES", p.max_nodes),
                             1, kNgramBranchMaxSuggestions);
    p.conf_thresh = std::clamp(env_float("UKA_NGRAM_CONF_THRESH", p.conf_thresh), 0.0f, 1.0f);
    p.split_match = std::clamp(env_int("UKA_NGRAM_SPLIT_MATCH", p.split_match), 1, 64);
    return p;
}

std::size_t NgramBranchIndex::KeyHash::operator()(const Key& key) const {
    uint64_t x = key.lo + 0x9e3779b97f4a7c15ull + (key.hi << 6) + (key.hi >> 2);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return static_cast<std::size_t>(x);
}

NgramBranchIndex::NgramBranchIndex(int32_t min_match) {
    configure(min_match);
}

void NgramBranchIndex::configure(int32_t min_match) {
    std::unique_lock lock(mutex_);
    const int32_t order = std::clamp(min_match, 1, kMaxOrder);
    if (order == order_) return;
    order_ = order;
    reset_locked();
}

void NgramBranchIndex::reset() {
    std::unique_lock lock(mutex_);
    reset_locked();
}

void NgramBranchIndex::reset_locked() {
    tail_.fill(0);
    tail_len_ = 0;
    table_.clear();
    positions_.clear();
    stream_.clear();
}

std::size_t NgramBranchIndex::entries() const {
    std::shared_lock lock(mutex_);
    return table_.size();
}

bool NgramBranchIndex::make_key(const int32_t* tokens, int32_t order, Key& key) {
    key = Key{};
    for (int32_t i = 0; i < order; ++i) {
        if (!valid_token(tokens[i])) return false;
        const uint64_t v = static_cast<uint32_t>(tokens[i]);
        if (i < 3) key.lo |= v << (kTokenBits * i);
        else key.hi |= v << (kTokenBits * (i - 3));
    }
    return true;
}

void NgramBranchIndex::note_successor(Entry& entry, int32_t token) {
    ++entry.total;
    for (uint32_t i = 0; i < entry.n_successors; ++i) {
        if (entry.successors[i].token == token) {
            ++entry.successors[i].count;
            return;
        }
    }
    if (entry.n_successors < kMaxSuccessors) {
        entry.successors[entry.n_successors++] = Successor{token, 1};
        return;
    }
    uint32_t weakest = 0;
    for (uint32_t i = 1; i < entry.n_successors; ++i) {
        if (entry.successors[i].count < entry.successors[weakest].count) weakest = i;
    }
    if (entry.successors[weakest].count == 1)
        entry.successors[weakest] = Successor{token, 1};
}

void NgramBranchIndex::append_tokens(const int32_t* tokens, std::size_t n) {
    if (!tokens) return;
    std::unique_lock lock(mutex_);
    for (std::size_t i = 0; i < n; ++i) {
        const int32_t token = tokens[i];
        if (!valid_token(token)) {
            tail_len_ = 0;
            positions_.clear();
            stream_.clear();
            continue;
        }
        const int32_t stream_index = static_cast<int32_t>(stream_.size());
        if (tail_len_ == order_) {
            Key key;
            if (make_key(tail_.data(), order_, key)) {
                note_successor(table_[key], token);
                positions_[key].push_back(stream_index - 1);
            }
            for (int32_t j = 1; j < order_; ++j) tail_[j - 1] = tail_[j];
            tail_[order_ - 1] = token;
        } else {
            tail_[tail_len_++] = token;
        }
        stream_.push_back(token);
    }
}

NgramBranchLookup NgramBranchIndex::lookup(const int32_t* recent_tokens, std::size_t n_recent,
                                           int32_t max_nodes, double timeout_ms) const {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    NgramBranchLookup result;
    if (!mutex_.try_lock_shared_for(std::chrono::duration<double, std::milli>(timeout_ms))) {
        result.timed_out = true;
        return result;
    }
    std::shared_lock lock(mutex_, std::adopt_lock);
    if (!recent_tokens || n_recent < static_cast<std::size_t>(order_) || max_nodes <= 0) return result;

    Key key;
    if (!make_key(recent_tokens + n_recent - order_, order_, key)) return result;
    const auto it = table_.find(key);
    if (it == table_.end()) return result;
    result.match_len = order_;

    std::array<Successor, kMaxSuccessors> successors = it->second.successors;
    const uint32_t n_successors = it->second.n_successors;
    for (uint32_t i = 1; i < n_successors; ++i) {
        const Successor v = successors[i];
        uint32_t j = i;
        while (j > 0 && (successors[j - 1].count < v.count ||
                         (successors[j - 1].count == v.count && successors[j - 1].token > v.token))) {
            successors[j] = successors[j - 1];
            --j;
        }
        successors[j] = v;
    }
    const int32_t limit = std::min<int32_t>({max_nodes, kNgramBranchMaxSuggestions,
                                             static_cast<int32_t>(n_successors)});
    for (int32_t i = 0; i < limit; ++i) {
        result.tokens[i].token = successors[i].token;
        result.tokens[i].count = successors[i].count;
        result.tokens[i].confidence = it->second.total
            ? static_cast<float>(static_cast<double>(successors[i].count) / it->second.total)
            : 0.0f;
    }
    result.n = limit;

    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (elapsed > timeout_ms) {
        result.n = 0;
        result.timed_out = true;
    }
    return result;
}

NgramBranchLookup NgramBranchIndex::lookup_chain(const int32_t* recent_tokens, std::size_t n_recent,
                                                 int32_t max_chain, double timeout_ms) const {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    NgramBranchLookup result;
    if (!mutex_.try_lock_shared_for(std::chrono::duration<double, std::milli>(timeout_ms))) {
        result.timed_out = true;
        return result;
    }
    std::shared_lock lock(mutex_, std::adopt_lock);
    if (!recent_tokens || n_recent < static_cast<std::size_t>(order_) || max_chain <= 0 ||
        stream_.empty()) {
        return result;
    }
    Key key;
    if (!make_key(recent_tokens + n_recent - order_, order_, key)) return result;
    const auto it = positions_.find(key);
    if (it == positions_.end()) return result;

    auto elapsed_ms = [&] {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    int32_t best_end = -1;
    int32_t best_len = 0;
    int32_t checked = 0;
    for (auto pos = it->second.rbegin(); pos != it->second.rend(); ++pos) {
        const int32_t end = *pos;
        if (end < 0 || end + 1 >= static_cast<int32_t>(stream_.size())) continue;
        if (best_len > 0 && end + 1 <= best_len) break;
        if ((++checked & 63) == 0 && elapsed_ms() > timeout_ms) {
            result.timed_out = true;
            return result;
        }
        int32_t len = order_;
        while (len < static_cast<int32_t>(n_recent) && end - len >= 0 &&
               stream_[static_cast<size_t>(end - len)] ==
                   recent_tokens[n_recent - 1 - static_cast<size_t>(len)]) {
            ++len;
        }
        if (len > best_len) {
            best_len = len;
            best_end = end;
            if (len >= static_cast<int32_t>(n_recent)) break;
        }
    }
    if (best_end < 0 || best_len < order_) return result;

    result.match_len = best_len;
    result.occurrence_end = best_end;
    const int32_t available = static_cast<int32_t>(stream_.size()) - (best_end + 1);
    const int32_t limit = std::min({max_chain, kNgramBranchMaxChain, available});
    const float confidence = ngram_v2_probability(best_len);
    for (int32_t i = 0; i < limit; ++i) {
        result.chain[i].token = stream_[static_cast<size_t>(best_end + 1 + i)];
        result.chain[i].confidence = confidence;
        result.chain[i].count = 1;
        if (i < kNgramBranchMaxSuggestions) result.tokens[i] = result.chain[i];
    }
    result.chain_len = limit;
    result.n = std::min(limit, kNgramBranchMaxSuggestions);

    if (elapsed_ms() > timeout_ms) {
        result = NgramBranchLookup{};
        result.timed_out = true;
    }
    return result;
}

bool ngram_branch_inject(TreeSpec& spec, const NgramBranchLookup& lookup,
                         float dflash_first_conf, const NgramBranchParams& params,
                         NgramBranchInjectionStats* stats, int32_t node_cap) {
    NgramBranchInjectionStats local;
    if (!stats) stats = &local;
    *stats = NgramBranchInjectionStats{};
    if (!params.enabled || spec.n_nodes < 1 || spec.n_nodes > kNgramBranchMaxTreeNodes)
        return false;
    if (params.v2)
        return ngram_branch_inject_v2(spec, lookup, params, *stats, node_cap);
    if (lookup.timed_out || lookup.match_len < params.min_match ||
        !(dflash_first_conf < params.conf_thresh)) {
        return false;
    }

    const int32_t cap = std::clamp(node_cap, 1, kNgramBranchMaxTreeNodes);
    int32_t toks[kNgramBranchMaxSuggestions];
    float confs[kNgramBranchMaxSuggestions];
    int32_t n_suggestions = 0;
    const int32_t wanted = std::min({lookup.n, params.max_nodes, kNgramBranchMaxSuggestions});
    for (int32_t i = 0; i < wanted; ++i) {
        const int32_t token = lookup.tokens[i].token;
        bool duplicate = false;
        for (int32_t j = 1; j < spec.n_nodes; ++j)
            if (spec.parent[j] == 0 && spec.tokens[j] == token) duplicate = true;
        for (int32_t j = 0; j < n_suggestions; ++j)
            if (toks[j] == token) duplicate = true;
        if (duplicate) {
            ++stats->merged;
            continue;
        }
        toks[n_suggestions] = token;
        confs[n_suggestions] = std::clamp(lookup.tokens[i].confidence, 1e-6f, 1.0f);
        ++n_suggestions;
    }
    if (n_suggestions == 0) return false;

    TreeSpec work = spec;
    bool replaced[kMaxTreeNodes] = {};
    const int32_t free_slots = cap - work.n_nodes;
    const int32_t n_replace = std::max(0, std::min(n_suggestions - std::max(0, free_slots),
                                                   work.n_nodes - 1));
    int32_t cursor = 0;
    for (int32_t r = 0; r < n_replace; ++r) {
        int32_t victim = -1;
        for (int32_t i = 1; i < work.n_nodes; ++i) {
            if (replaced[i]) continue;
            bool leaf = true;
            for (int32_t child = 1; child < work.n_nodes; ++child) {
                if (work.parent[child] == i) {
                    leaf = false;
                    break;
                }
            }
            if (!leaf) continue;
            if (victim < 0 || work.score[i] < work.score[victim] ||
                (work.score[i] == work.score[victim] && i > victim)) {
                victim = i;
            }
        }
        if (victim < 0) break;
        replaced[victim] = true;
        work.tokens[victim] = toks[cursor];
        work.parent[victim] = 0;
        work.depth[victim] = 1;
        work.score[victim] = std::log(confs[cursor]);
        work.spine_mask &= ~(1u << victim);
        ++cursor;
        ++stats->replaced;
    }
    while (cursor < n_suggestions && work.n_nodes < cap) {
        const int32_t i = work.n_nodes++;
        work.tokens[i] = toks[cursor];
        work.parent[i] = 0;
        work.depth[i] = 1;
        work.score[i] = std::log(confs[cursor]);
        work.spine_mask &= ~(1u << i);
        ++cursor;
        ++stats->appended;
    }
    stats->injected = stats->replaced + stats->appended;
    if (stats->injected == 0 || !rebuild_tree_spec(work)) return false;
    spec = work;
    return true;
}

int32_t ngram_branch_baseline_accepted(const TreeSpec& baseline,
                                       const int32_t* path_preds,
                                       int32_t n_keep) {
    if (!path_preds || n_keep <= 0 || baseline.n_nodes < 1) return 0;
    int32_t accepted_path = 1;
    int32_t node = 0;
    for (int32_t r = 0; r < n_keep; ++r) {
        int32_t next = -1;
        for (int32_t child = 1; child < baseline.n_nodes; ++child) {
            if (baseline.parent[child] == node && baseline.tokens[child] == path_preds[r]) {
                next = child;
                break;
            }
        }
        if (next < 0 || accepted_path >= n_keep) break;
        node = next;
        ++accepted_path;
    }
    return accepted_path;
}

} // namespace uka
