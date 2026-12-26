#include "engine_backend.hpp"
#include "spec_rollback.hpp"
#include "engine_internal.hpp"
#include "uka/env_flags.hpp"
#include "uka/jp_suffix.hpp"
#include "uka/kernels.hpp"
#include "uka/lmhead_fused.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/quant.hpp"
#include "uka/sequoia_tree.hpp"
#include "uka/tree_evict_lut.hpp"
#include "uka/tree_evict_select.hpp"
#include "uka/tree_indexer_layout.hpp"
#include "uka/tree_qsa_ple.hpp"
#include "uka/treewy_gdn.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <new>
#include <thread>
#include <unistd.h>

namespace uka {

using namespace engine_detail;

static bool treewy_enabled() {
    static const bool enabled = std::getenv("UKA_TREEWY") && !std::getenv("UKA_NO_TREEWY");
    return enabled;
}

namespace {

bool tree_diag_enabled() {
    const char* value = std::getenv("UKA_TREE_DIAG");
    return value && value[0] && std::strcmp(value, "0") != 0 &&
           std::strcmp(value, "off") != 0 && std::strcmp(value, "false") != 0;
}

int tree_diag_child(const TreeSpec& tree, int parent, int32_t token) {
    for (int child = 1; child < tree.n_nodes; ++child) {
        if (tree.parent[child] == parent && tree.tokens[child] == token) return child;
    }
    return -1;
}

struct TreeDiagEvent {
    int round = 0;
    int pos0 = 0;
    int draft_k = 0;
    int selected_nodes = 0;
    int accepted_drafts = 0;
    int n_keep = 0;
    bool fallback = false;
    double step_ms = 0.0;
    double selected_expected = 0.0;
    double selected_cost = 0.0;
    double oracle_expected = 0.0;
    int eval_count = 0;
    int32_t eval_nodes[8] = {};
    double eval_expected[8] = {};
    double eval_cost[8] = {};
    double eval_score[8] = {};
    const TreeSpec* spec = nullptr;
    const TreeSpec* oracle = nullptr;
    const int32_t* path = nullptr;
    const int32_t* path_preds = nullptr;
    const DForkCands* cands = nullptr;
};

void emit_tree_diag(const TreeDiagEvent& e) {
    if (!e.spec || !e.oracle || !e.path || !e.path_preds || !e.cands) return;

    bool false_evict = false;
    int false_evict_depth = -1;
    int oracle_accepted = 0;
    int selected_node = 0;
    int oracle_node = 0;
    for (int r = 0; r < e.n_keep && r < e.draft_k; ++r) {
        const int32_t target = e.path_preds[r];
        const int oracle_child = tree_diag_child(*e.oracle, oracle_node, target);
        if (oracle_child < 0) break;
        ++oracle_accepted;
        const int selected_child = e.fallback ? -1 : tree_diag_child(*e.spec, selected_node, target);
        if (selected_child < 0) {
            false_evict = true;
            false_evict_depth = r + 1;
            break;
        }
        selected_node = selected_child;
        oracle_node = oracle_child;
    }

    std::string out;
    out.reserve(12288);
    auto appendf = [&out](const char* fmt, auto... args) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), fmt, args...);
        out += buf;
    };
    auto append_int_array = [&](const char* key, const int32_t* values, int count) {
        out += ",\"";
        out += key;
        out += "\":[";
        for (int i = 0; i < count; ++i) {
            if (i) out += ',';
            appendf("%d", values[i]);
        }
        out += ']';
    };
    auto append_double_array = [&](const char* key, const double* values, int count) {
        out += ",\"";
        out += key;
        out += "\":[";
        for (int i = 0; i < count; ++i) {
            if (i) out += ',';
            appendf("%.9g", values[i]);
        }
        out += ']';
    };

    appendf("{\"round\":%d,\"pos0\":%d,\"draft_k\":%d", e.round, e.pos0, e.draft_k);
    appendf(",\"selected_nodes\":%d,\"tree_nodes\":%d,\"accepted_drafts\":%d",
            e.selected_nodes, e.spec->n_nodes, e.accepted_drafts);
    appendf(",\"fallback\":%s,\"step_ms\":%.6f", e.fallback ? "true" : "false", e.step_ms);
    appendf(",\"selected_expected\":%.9g,\"selected_cost\":%.9g",
            e.selected_expected, e.selected_cost);
    appendf(",\"oracle_nodes\":%d,\"oracle_expected\":%.9g,\"oracle_accepted\":%d",
            e.oracle->n_nodes, e.oracle_expected, oracle_accepted);
    appendf(",\"false_evict\":%s,\"false_evict_depth\":%d",
            false_evict ? "true" : "false", false_evict_depth);

    out += ",\"depth_events\":[";
    bool first_event = true;
    for (int r = 0; r < e.n_keep && r < e.draft_k; ++r) {
        const int32_t target = e.path_preds[r];
        int rank = -1;
        float prob = 0.0f;
        for (int j = 0; j < e.cands[r].n; ++j) {
            if (e.cands[r].toks[j] == target) {
                rank = j;
                prob = e.cands[r].probs[j];
                break;
            }
        }
        const bool accepted = !e.fallback && tree_diag_child(*e.spec, e.path[r], target) >= 0;
        if (!first_event) out += ',';
        first_event = false;
        appendf("{\"depth\":%d,\"accepted\":%s,\"gold_token\":%d,\"gold_rank\":%d,\"gold_prob\":%.9g}",
                r + 1, accepted ? "true" : "false", target, rank, double(prob));
    }
    out += ']';

    append_int_array("eval_nodes", e.eval_nodes, e.eval_count);
    append_double_array("eval_expected", e.eval_expected, e.eval_count);
    append_double_array("eval_cost", e.eval_cost, e.eval_count);
    append_double_array("eval_score", e.eval_score, e.eval_count);
    append_int_array("path", e.path, e.n_keep);
    append_int_array("path_target", e.path_preds, e.n_keep);
    append_int_array("spec_tokens", e.spec->tokens, e.spec->n_nodes);
    append_int_array("spec_parent", e.spec->parent, e.spec->n_nodes);
    append_int_array("spec_depth", e.spec->depth, e.spec->n_nodes);
    append_int_array("oracle_tokens", e.oracle->tokens, e.oracle->n_nodes);
    append_int_array("oracle_parent", e.oracle->parent, e.oracle->n_nodes);
    append_int_array("oracle_depth", e.oracle->depth, e.oracle->n_nodes);

    out += ",\"cand_toks\":[";
    for (int pos = 0; pos < e.draft_k; ++pos) {
        for (int j = 0; j < kMaxBranch; ++j) {
            if (pos || j) out += ',';
            appendf("%d", e.cands[pos].toks[j]);
        }
    }
    out += "],\"cand_probs\":[";
    for (int pos = 0; pos < e.draft_k; ++pos) {
        for (int j = 0; j < kMaxBranch; ++j) {
            if (pos || j) out += ',';
            appendf("%.9g", double(e.cands[pos].probs[j]));
        }
    }
    out += "]}";
    std::fprintf(stderr, "TREE_DIAG %s\n", out.c_str());
}

} // namespace

bool UkaEngine::set_tree_spec(int nodes, std::string& err) {
    if (!dflash2_.is_loaded()) { err = "--tree-spec requires --dflash2"; return false; }
    if (!mix_ && !exl3_ && w_token_embd_.type != TensorType::Q8_0 && w_token_embd_.type != TensorType::Q5_K) {
        err = "--tree-spec on GGUF requires a Q8_0 or Q5_K token embedding";
        return false;
    }
    if (dflash2_.has_gathered_vocab()) {
        err = "tree speculation requires --dflash2-vocab full";
        return false;
    }
    const bool evict = tree_evict_requested();
    const auto& cfg = model_.config();
    const bool calibrated_35b = !mix_ && !exl3_ && device_moe_decode_ && !kv_int8_ &&
        cfg.embedding_length == 2048 && cfg.block_count == 40 && cfg.expert_count == 256 &&
        rt_.primary().arch.rfind("gfx1201", 0) == 0 &&
        std::getenv("UKA_GGUF_PARALLEL_TREE") && !treewy_enabled() &&
        dflash2_.max_draft_tokens() == 7 && !std::getenv("UKA_TREE_EVICT_LEGACY_LUT");
    const bool qwen125b_4bpw = exl3_ && cfg.embedding_length == 2560 && cfg.block_count == 48 &&
        cfg.expert_count == 512 && cfg.expert_used_count == 10 && cfg.expert_ffn_length == 640 &&
        cfg.vocab_size == 248320 && exl3_->nominal_bpw() >= 3.90 && exl3_->nominal_bpw() <= 4.20;
    const auto set = !evict ? TreeEvictSet::Legacy :
        calibrated_35b ? TreeEvictSet::Qwen35BAllHot :
        qwen125b_4bpw ? TreeEvictSet::Qwen125BExl3_4bpw : tree_evict_set();
    if (evict) {
        TreeEvictProfile profile;
        profile.exl3 = bool(exl3_);
        profile.embedding_length = cfg.embedding_length;
        profile.block_count = cfg.block_count;
        profile.expert_count = cfg.expert_count;
        profile.expert_used_count = cfg.expert_used_count;
        profile.expert_ffn_length = cfg.expert_ffn_length;
        profile.vocab_size = cfg.vocab_size;
        profile.nominal_bpw = exl3_ ? exl3_->nominal_bpw() : 0.0;
        profile.hot_per_layer = hot_per_layer_;
        profile.hot_uniform = hot_uniform_;
        profile.placement_fp = ckpt_placement_;
        profile.kv_int8 = kv_int8_;
        profile.dual_gpu = rt_.has_helper();
        profile.primary_arch = std::string_view(rt_.primary().arch);
        profile.helper_arch = rt_.has_helper() ? std::string_view(rt_.helper().arch) : std::string_view();
        profile.draft_max_tokens = dflash2_.max_draft_tokens();
        profile.device_moe_decode = device_moe_decode_;
        profile.parallel_gguf_tree = std::getenv("UKA_GGUF_PARALLEL_TREE") != nullptr;
        profile.treewy = treewy_enabled();
        const auto assessment = tree_evict_assess_lut(set, profile);
        const char* set_name = set == TreeEvictSet::Qwen35BAllHot ? "qwen35b-all-hot" :
            set == TreeEvictSet::Qwen125BExl3_4bpw ? "qwen125b-exl3-4bpw" :
            set == TreeEvictSet::Compact ? "compact" :
            set == TreeEvictSet::Wide ? "wide" : "legacy";
        std::fprintf(stderr,
                     "[uka] EVICT LUT profile: backend=%s geom=%u/%u/%ux%u/%u vocab=%u bpw=%.2f "
                     "hot=%d uniform=%d placement_fp=%016llx kv=%s gpu=%s+%s draft=%d\n",
                     profile.exl3 ? "exl3" : "gguf", profile.embedding_length, profile.block_count,
                     profile.expert_count, profile.expert_used_count, profile.expert_ffn_length,
                     profile.vocab_size, profile.nominal_bpw, profile.hot_per_layer,
                     profile.hot_uniform ? 1 : 0, static_cast<unsigned long long>(profile.placement_fp),
                     profile.kv_int8 ? "int8" : "fp16", rt_.primary().arch.c_str(),
                     rt_.has_helper() ? rt_.helper().arch.c_str() : "none", profile.draft_max_tokens);
        if (assessment.status == TreeEvictLutStatus::Exact) {
            std::fprintf(stderr, "[uka] EVICT LUT %s: exact calibrated profile (%s)\n",
                         set_name, assessment.reason);
        } else {
            std::fprintf(stderr, "[uka] WARNING: EVICT LUT %s is %s: %s%s\n",
                         set_name,
                         assessment.status == TreeEvictLutStatus::Mismatch ? "MISMATCHED" : "UNCALIBRATED",
                         assessment.reason,
                         assessment.status == TreeEvictLutStatus::Mismatch ?
                             " (width choices may invert throughput)" :
                             " (treat width choices as heuristic)");
            if (const char* strict = std::getenv("UKA_TREE_EVICT_LUT_STRICT");
                strict && env_flag_default_on(strict)) {
                err = std::string("EVICT LUT is not exact for the active profile: ") + assessment.reason;
                return false;
            }
        }
    }
    ngram_branch_params_ = NgramBranchParams::from_env();
    ngram_branch_enabled_ = ngram_branch_params_.enabled;
    if (ngram_branch_enabled_) {
        nodes = std::min(nodes, kNgramBranchMaxTreeNodes);
        ngram_branch_.configure(ngram_branch_params_.min_match);
    }
    const char* pre_capture = std::getenv("UKA_TREE_PRECAPTURE");
    if (evict || (pre_capture && std::string_view(pre_capture) == "1")) {
        hipSetDevice(rt_.primary().id);
        std::span<const int> verify_nodes = tree_evict_verify_nodes(set);
        std::vector<int> capped_verify_nodes;
        if (ngram_branch_enabled_) {
            for (const int n : verify_nodes)
                if (n <= kNgramBranchMaxTreeNodes) capped_verify_nodes.push_back(n);
            verify_nodes = capped_verify_nodes;
        }
        if (!dflash2_.pre_capture_per_N(0, rt_.primary_stream(), err, verify_nodes,
                                        set != TreeEvictSet::Legacy)) return false;
    }
    tree_evict_ = evict;
    tree_evict_set_ = set;
    tree_nodes_ = std::clamp(nodes, calibrated_35b && !evict ? 1 : 2, kMaxVerifyT);
    DForkTreeParams& dp = dfork_.params_mut();
    dp.max_nodes  = tree_nodes_ - 1;
    dp.beam_width = kMaxTreeNodes - 1; // W >= B keeps the top-B selection exact
    dp.max_forks  = kMaxTreeNodes - 1;
    dp.selector_gamma = 0.0;
    if (env_flag_default_on(std::getenv("UKA_TREE_SELECTOR"))) {
        const char* value = std::getenv("UKA_TREE_SELECTOR_GAMMA");
        char* end = nullptr;
        const float gamma = value ? std::strtof(value, &end) : 0.5f;
        if ((value && (end == value || *end != '\0')) || !std::isfinite(gamma) || gamma < 0.0f) {
            err = "UKA_TREE_SELECTOR_GAMMA requires a finite nonnegative number";
            return false;
        }
        dp.selector_gamma = gamma;
    }
    tree_spec_ = true;

    // A4B Japanese missing-candidate graft (UKA_TREE_JP_GRAFT=1). This is a
    // CPU-only draft-proposal perturbation: no target rows/kernels change.
    // Default-off keeps both the PMI stream and the tree construction exactly
    // on the legacy path.
    dp.jp_graft = JpGraftParams::from_env();
    if (dp.jp_graft.enabled) {
        if (dp.jp_graft.static_suffix && dp.jp_graft.suffix_tokens.empty() &&
            dp.jp_graft.max_table > 0) {
            dp.jp_graft.suffix_tokens = collect_jp_suffix_token_ids(
                tok_.vocab_size(), [&](int32_t id) { return tok_.decode(id); },
                dp.jp_graft.max_table);
        }
        std::fprintf(stderr,
                     "[uka] JP trigram graft ON (width=%d, dynamic=%d, static=%d table=%zu, "
                     "min_count=%u, qscale=%.2f/%.2f, trigger=%.2f)\n",
                     dp.jp_graft.width, dp.jp_graft.dynamic_trigram ? 1 : 0,
                     dp.jp_graft.static_suffix ? 1 : 0, dp.jp_graft.suffix_tokens.size(),
                     dp.jp_graft.min_count, dp.jp_graft.qscale, dp.jp_graft.static_qscale,
                     dp.jp_graft.static_trigger);
    }
    if (ngram_branch_enabled_ && ngram_branch_params_.v2) {
        std::fprintf(stderr,
                     "[uka] N-gram v2 chain injection ON (min_match=%d, split_match=%d, tree_cap=%d)\n",
                     ngram_branch_params_.min_match, ngram_branch_params_.split_match,
                     kNgramBranchMaxTreeNodes);
    } else if (ngram_branch_enabled_) {
        std::fprintf(stderr,
                     "[uka] N-gram branch injection ON (min_match=%d, max_nodes=%d, conf_thresh=%.2f, tree_cap=%d)\n",
                     ngram_branch_params_.min_match, ngram_branch_params_.max_nodes,
                     ngram_branch_params_.conf_thresh, kNgramBranchMaxTreeNodes);
    }

    // Expert-aware DForkTree scoring (UKA_EXPERT_AWARE=1; off by default and
    // bit-identical to the legacy path when off): predicted expert footprints
    // penalize draft nodes that would fetch non-resident experts during
    // verify. UKA_EXPERT_LAMBDA sets the penalty weight (default 0.05),
    // UKA_EXPERT_W_HOT / UKA_EXPERT_W_COLD the residency weights (1.0 / 4.0).
    expert_aware_ = std::getenv("UKA_EXPERT_AWARE") != nullptr;
    if (expert_aware_) {
        if (const char* e = std::getenv("UKA_EXPERT_LAMBDA")) dp.lambda_expert = std::atof(e);
        else dp.lambda_expert = 0.05f;
        if (const char* e = std::getenv("UKA_EXPERT_W_HOT"))  dfork_.expert_cost().w_hot  = float(std::atof(e));
        if (const char* e = std::getenv("UKA_EXPERT_W_COLD")) dfork_.expert_cost().w_cold = float(std::atof(e));
        const ExpertSet hot_mask = hot_resident_mask();
        dfork_.expert_cost().hot = hot_mask;
        expert_tracker_.set_hot_mask(hot_mask);
        expert_tracker_.reset();
        tok_experts_.clear();
        expert_global_.clear();
        expert_pending_.clear();
        expert_step_union_.clear();
        for (auto& s : ea_node_sets_) s.clear();
        std::fprintf(stderr, "[uka] expert-aware speculation ON (lambda=%.3f, w_hot=%.2f, w_cold=%.2f, hot_ids=%d)\n",
                     dp.lambda_expert, dfork_.expert_cost().w_hot, dfork_.expert_cost().w_cold,
                     hot_mask.popcount());
    }
    return true;
}

bool UkaEngine::ensure_tree_scratch(std::string& err) {
    if (tree_ready_) return true;
    if (!verify_ready_) { err = "tree spec requires verify scratch"; return false; }
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int h_v      = geometry.value_heads();
    const int Sd       = static_cast<int>(cfg.ssm_state_size);
    const int hc_dim   = geometry.hc_width();
    const int n_kv     = static_cast<int>(cfg.head_count_kv);
    const int hd       = geometry.attention_head_dim();
    const int H        = geometry.hidden();
    if (!gpu_status(hipSetDevice(rt_.primary().id), err)) return false;
    auto alloc_v = [&](auto*& p, size_t cnt) -> bool {
        return alloc_vram(p, cnt, verify_vram_allocs_, err);
    };
    // Per-node staged [state Sd*h_v*Sd | conv gdn_width_*(k-1)] shared across all
    // GDN layers: each layer's pass fully consumes the staged slots and the
    // commit replays the accepted path from the persisted per-layer inputs,
    // so ~26 MB total suffices instead of ~26 MB per GDN layer.
    const size_t st_elems  = size_t(Sd) * h_v * Sd;
    const size_t cv_elems  = size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1);
    if (!alloc_v(v_tree_gdn_, size_t(kMaxVerifyT) * (st_elems + cv_elems))) {
        free_verify_scratch(); return false;
    }
    // Per-node ancestor KV table: each node's transformed K/V in its own slot,
    // gathered by anc_map during the single-pass tree attention — the committed
    // ring is read directly, so no [committed | path tail] scratch-ring copy
    // (or DFS re-append) is needed anymore.
    if (kv_int8_) {
        if (!alloc_v(v_qsa_anc_k8_, size_t(kMaxVerifyT) * n_kv * hd) ||
            !alloc_v(v_qsa_anc_v8_, size_t(kMaxVerifyT) * n_kv * hd) ||
            !alloc_v(v_qsa_anc_ks_, size_t(kMaxVerifyT) * n_kv * (hd / 32)) ||
            !alloc_v(v_qsa_anc_vs_, size_t(kMaxVerifyT) * n_kv * (hd / 32))) {
            free_verify_scratch();
            return false;
        }
    } else {
        if (!alloc_v(v_qsa_anc_k_, size_t(kMaxVerifyT) * n_kv * hd) ||
            !alloc_v(v_qsa_anc_v_, size_t(kMaxVerifyT) * n_kv * hd)) {
            free_verify_scratch();
            return false;
        }
    }
    if (decode_index_enabled_ &&
        (!alloc_v(v_idx_q16_, size_t(kMaxVerifyT) * 4 * 128) ||
         !alloc_v(v_idx_scores_, size_t(kMaxVerifyT) * ((max_seq_ + 31) / 32)) ||
         !alloc_v(v_idx_tiles_, size_t(kMaxVerifyT) * kernels::kMaxSparseTiles))) {
        free_verify_scratch();
        return false;
    }
    if (!alloc_v(v_ple_hist_, size_t(kMaxVerifyT) * hc_dim * 9)) { free_verify_scratch(); return false; }
    if (!alloc_v(v_tree_gather_, size_t(kMaxVerifyT) * size_t(spec_tap_width(H)))) { free_verify_scratch(); return false; }
    tree_ready_ = true;
    return true;
}

// Forward all N = spec.n_nodes tree rows through the EXL3 target model in ONE
// topological single pass per kernel: each launch iterates nodes in node order
// (topological — parents precede children) with the owning thread/wave reading
// the parent's staged state, and QSA gathers each node's ancestor path from a
// per-node KV table plus the committed ring via anc_map — the same byte stream
// and reduction order as the per-token kernels, so each node's outputs are
// bit-identical to a linear verify of that path. PLE keeps a staged per-node
// history; the committed ring/state/hist stay read-only and commit_tree_state
// installs the accepted path.
bool UkaEngine::verify_tree_exl3(const TreeSpec& spec, std::vector<int32_t>& out_preds, std::string& err) {
    if (!require_valid_state(err)) return false;
    const int N = spec.n_nodes;
    if (N < 1 || N > kMaxVerifyT) { err = "tree verify: bad node count"; return false; }
    if (expert_aware_)
        for (int t = 0; t < N; ++t) ea_node_sets_[t].clear();
    const auto& cfg = model_.config();
    const auto rope = cfg.rope_params();
    const ModelGeometry geometry(cfg);
    const int H        = geometry.hidden();
    const int FFN      = geometry.expert_hidden();
    const int hc       = geometry.hc_streams();
    const int hc_dim   = geometry.hc_width();
    const int hc_lr    = geometry.hc_rank();
    const int k_used   = geometry.experts_per_token();
    const int n_exp    = geometry.experts();
    const int n_layers = static_cast<int>(cfg.block_count);
    const int Sd       = static_cast<int>(cfg.ssm_state_size);
    const int h_k      = geometry.key_heads();
    const int h_v      = geometry.value_heads();
    const int V        = static_cast<int>(cfg.ssm_inner_size);
    const int qk       = Sd * h_k;
    const int Cexp     = 3 * V;
    const float eps    = cfg.rms_eps;
    const size_t max_pairs = size_t(kMaxVerifyT) * k_used;

    if (!gpu_status(hipSetDevice(rt_.primary().id), err)) return false;
    hipStream_t ps = rt_.primary_stream();
    hipStream_t hs = rt_.helper_stream();
    hipStream_t xs = rt_.primary_xfer_stream();
    // Order behind any in-flight async commit replay.
    if (!gdn_commit_wait(ps, err)) return false;

    if (!ensure_prefill_scratch(512, err)) return false;
    PfScratch& S = pf_scr_;
    __half* e_x = S.exl3_x;
    __half* e_xr = S.exl3_xr;
    __half* e_hh = S.exl3_hh;
    SharedBuffer& pf_shared = S.shared;
    void *pfs_d0 = S.pfs_d0, *pfs_d1 = S.pfs_d1;

    uint8_t* psp = static_cast<uint8_t*>(pf_shared.host_ptr);
    auto ptake = [&](size_t bytes) -> void* {
        void* p = psp;
        psp += (bytes + 63) & ~size_t(63);
        return p;
    };
    auto to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(pf_shared.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(pfs_d0) + off);
    };
    auto to_d1 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(pf_shared.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(pfs_d1) + off);
    };
    auto v_to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d0_) + off);
    };
    auto v_to_d1 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d1_) + off);
    };

    __half*     sh_x_fp16   = static_cast<__half*>(ptake(size_t(kMaxVerifyT) * H * sizeof(__half)));
    Exl3Expert* sh_hot_e    = static_cast<Exl3Expert*>(ptake(max_pairs * sizeof(Exl3Expert)));
    Exl3Expert* sh_cold_e   = static_cast<Exl3Expert*>(ptake(max_pairs * sizeof(Exl3Expert)));
    float*      sh_hot_w    = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    float*      sh_cold_w   = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    int32_t*    sh_ghot_off    = static_cast<int32_t*>(ptake((max_pairs + 1) * sizeof(int32_t)));
    int32_t*    sh_gcold_off   = static_cast<int32_t*>(ptake((max_pairs + 1) * sizeof(int32_t)));
    int32_t*    sh_ghot_tok    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_tok   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_grp    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_grp   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_sgu    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_sdn    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_sgu   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_sdn   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_tpair  = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_tpair = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    float*      sh_cold_out = static_cast<float*>(ptake(size_t(kMaxVerifyT) * H * sizeof(float)));
    int32_t*    sh_flags    = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    int32_t*    sh_counts   = static_cast<int32_t*>(ptake(kExl3TreeMoeCountInts * sizeof(int32_t)));
    int32_t*    sh_toks     = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    __half*     hot16       = e_hh;
    __half*     cold16      = exl3_ ? e_hh + size_t(kMaxVerifyT) * H : nullptr;

    const auto dense_kernel = (use_gguf_decode_order() || exl3_) && !expert_aware_
        ? DenseRows::Gemv : DenseRows::Gemm;
    auto dense_mm = [&](const DeviceTensor& w, const float* x, float* y, int rows, int cols) {
        if (dense_kernel == DenseRows::Gemv)
            project_dense_rows_decode_parity(w, x, y, N, rows, cols, ps);
        else
            project_dense_rows(w, x, y, N, rows, cols, ps, dense_kernel);
    };
    auto proj_mm = [&](const DeviceTensor& w, const float* x32, const __half* x16,
                       float* y, int rows, int cols) {
        return project_verify_rows(w, x32, x16, y, e_xr, N, rows, cols,
                                   ps, err, bool(exl3_), dense_kernel);
    };
    // Tree verify never writes the committed KV ring directly; the accepted
    // path (including indexer pooled keys) is replayed by commit_tree_state.

    // Per-node PLE contexts resolved along ancestor paths (root falls back to
    // committed ple_prev_ exactly like the linear path).
    std::future<bool> speculative_candidate_prefetch;
    auto upload_ple = [&] {
        return gpu_status(hipMemcpyAsync(vb_ple_emb_, vs_ple_host_, size_t(N) * H * sizeof(float),
                                         hipMemcpyHostToDevice, ps), err);
    };
    {
        int32_t ctx[kMaxTreeNodes][3];
        const int32_t committed[2] = {ple_prev_[1], ple_prev_[0]}; // newest first
        kernels::tree_ple_contexts(spec, committed, static_cast<int32_t>(cfg.ple_eos_token_id), &ctx[0][0]);
        if (ple_ng8_) {
            std::vector<PleNg8::Context> contexts;
            contexts.reserve(N);
            for (int i = 0; i < N; ++i) contexts.push_back({ctx[i][0], ctx[i][1], ctx[i][2]});
            speculative_candidate_prefetch = ahead_of_use_lookup(std::move(contexts), vs_ple_host_, err);
        } else if (mix_) {
            if (!cfg.disable_ple) {
                for (int i = 0; i < N; ++i)
                    if (!lookup_mix_ple(ctx[i], vs_ple_host_ + size_t(i) * H, err)) return false;
                if (!upload_ple()) return false;
            }
        } else {
            for (int i = 0; i < N; ++i) compute_ple_ctx(ctx[i], vs_ple_host_ + size_t(i) * H);
            if (!upload_ple()) return false;
        }
    }
    for (int i = 0; i < N; ++i) {
        sh_toks[i]     = spec.tokens[i];
        vs_posids_[i]  = spec.position_ids[i];
        vs_parent_[i]  = spec.parent[i];
    }
    // anc_map[i][d] = node index at depth d on node i's ancestor path (self at
    // d = depth[i]): positions base_pos+d gather table row anc_map[i][d].
    for (int i = 0; i < N; ++i) {
        int a = i;
        for (int d = spec.depth[i]; d >= 0; --d) {
            vs_anc_path_[i * kMaxTreeNodes + d] = a;
            a = spec.parent[a];
        }
    }
    const int32_t* d_posids = v_to_d0(vs_posids_);
    const int32_t* d_parent = v_to_d0(vs_parent_);
    static const bool skip_leaves = env_flag_default_off(std::getenv("UKA_TREE_SKIP_LEAF_STATE"));
    const int32_t* leaf_mask = nullptr;
    if (skip_leaves) {
        vs_parent_[kMaxVerifyT] = int32_t(engine_detail::replay_leaf_mask({vs_parent_, size_t(N)}));
        leaf_mask = d_parent + kMaxVerifyT;
    }
    const int32_t* d_ancmap = v_to_d0(vs_anc_path_);
    if (mix_) {
        embed_mix(to_d0(sh_toks), 0, vb_R_, N, ps);
    } else if (exl3_) {
        launch_exl3_embed_batch_hc(static_cast<const uint16_t*>(w_token_embd_.ptr),
                                   to_d0(sh_toks), vb_R_, N, H, hc, ps);
    } else if (w_token_embd_.type == TensorType::Q5_K) {
        kernels::launch_embed_q5_k_to_hc_batch(w_token_embd_.ptr, to_d0(sh_toks), vb_R_, N, H, hc, ps);
    } else {
        kernels::launch_embed_q8_0_to_hc_batch(w_token_embd_.ptr, to_d0(sh_toks), vb_R_, N, H, hc, ps);
    }

    if (speculative_candidate_prefetch.valid()) {
        if (!speculative_candidate_prefetch.get()) return false;
        if (!upload_ple()) return false;
    }

    const bool qwen35b_gguf = !mix_ && !exl3_ && cfg.embedding_length == 2048 &&
        cfg.block_count == 40 && cfg.expert_count == 256;
    const bool native_backend = rt_.primary().name.find("native KFD") != std::string::npos;
    const Exl3TreeRouting routing{
        .host_observer = expert_aware_ || save_profile_ || expert_trace_fp_,
        .helper = rt_.has_helper(),
    };
    const bool exl3_graph = exl3_ && native_backend && env_flag_default_on(std::getenv("UKA_EXL3_TREE_GRAPH"));
    // Captured graphs cannot bake in a request-dependent prefix length.
    const bool stage_prefix = kv_copy_ && !kv_int8_ && kv_prefix_fits(spec.base_pos, max_seq_);
    const bool graph_eligible = !kv_copy_ && (std::getenv("UKA_TREE_GRAPH") || exl3_graph) && !std::getenv("UKA_NO_GRAPH") && (!exl3_ || exl3_graph) &&
        !qwen35b_gguf && !treewy_enabled() && !expert_aware_ && (!save_profile_ || mix_) &&
        !std::getenv("UKA_TREE_DEBUG") && (mix_ || vb_routed_groups_ || exl3_graph) && N > 1 &&
        N <= kernels::RoutedMoeGroups::max_rows &&
        std::all_of(layers_.begin(), layers_.end(), [&](const auto& lw) {
            if (exl3_) return routing.on_device(lw);
            return (mix_ || !(kv_int8_ && decode_index_enabled_ && decode_index_valid_ && lw.has_indexer)) &&
                (mix_ || kernels::supports_grouped_routed_moe(lw.exp_gate_type, lw.exp_up_type,
                                                                            lw.exp_down_type, H, FFN, k_used, n_exp));
        });
    // Record the GPU-only body. Input staging and the sampling head stay
    // outside the graph so they can consume each round's host updates.
    const auto record = [&]() -> bool {
    std::vector<int32_t> b_head_vec(size_t(n_exp) * 32, -1);
    int32_t* b_head = b_head_vec.data();
    std::vector<int32_t> b_active(max_pairs), b_next(max_pairs),
        b_tok(max_pairs), b_jdx(max_pairs);
    auto moe_pick = [](int blocks, int cols, int target, const char* env) {
        int splits = 1;
        if (blocks < target && cols >= 256) {
            splits = (target + blocks - 1) / blocks;
            const int bound = cols / 256;
            if (splits > bound) splits = bound;
            if (splits > 32) splits = 32;
        }
        if (const char* e = std::getenv(env)) splits = std::atoi(e) < 1 ? 1 : std::atoi(e);
        return splits;
    };
    auto moe_splits_gu = [&](int cnt) {
        return moe_pick((FFN / 128) * cnt * 2, 4096, 640, "UKA_PREP_SPLITS");
    };
    auto moe_splits_dn = [&](int cnt) {
        return moe_pick((H / 128) * cnt, 4096, 160, "UKA_DOWN_SPLITS");
    };
    int split_class[16]{}, gu_splits[16]{}, down_splits[16]{};
    int tree_smax_gu = 0, tree_smax_dn = 0;
    for (int c = 1; c <= k_used; ++c) {
        gu_splits[c] = moe_splits_gu(c);
        down_splits[c] = moe_splits_dn(c);
        tree_smax_gu = std::max(tree_smax_gu, gu_splits[c]);
        tree_smax_dn = std::max(tree_smax_dn, down_splits[c]);
        int rep = 1;
        while (gu_splits[rep] != gu_splits[c] || down_splits[rep] != down_splits[c]) ++rep;
        split_class[c] = rep;
    }
    Exl3TreeMoeSplits tree_splits{};
    for (int c = 0; c < 16; ++c) {
        tree_splits.split_class[c] = split_class[c];
        tree_splits.gu[c] = gu_splits[c];
        tree_splits.down[c] = down_splits[c];
    }
    static const bool fused_group_build_env = [] {
        const char* e = std::getenv("UKA_FUSED_GROUP_BUILD");
        return !e || e[0] != '0';
    }();
    static const bool pair_projections = [&] {
        const char* e = std::getenv("UKA_EXL3_TREE_PAIR");
        if (e) return e[0] != '0';
        return native_backend;
    }();
    static const bool attention_pair_projections = [] {
        const char* e = std::getenv("UKA_EXL3_TREE_ATTN_PAIR");
        return e && e[0] != '0';
    }();
    const int tree_pair_cap = N * k_used;
    const int tree_build_scratch_ints = n_exp * 32 + 7 * tree_pair_cap;
    int32_t* tree_counts_d = S.moe_scratch + tree_build_scratch_ints;

    // Only the primary consumes hot group metadata. Reuse the idle prefill
    // buffers for native device routing, so persistent blocks read the split
    // tables from VRAM. The build event publishes them to the hot stream and
    // the hot completion wait protects reuse by the next layer.
    // moe_exp holds n_exp entries. One Exl3MoeMeta has space for at least
    // 6 * max_T * k_used + 1 ints, including the final group offset.
    const bool local_hot = native_backend && exl3_ && tree_pair_cap <= n_exp && N <= S.max_T;
    auto* d_hot_e = local_hot ? S.moe_exp : to_d0(sh_hot_e);
    auto* d_ghot_off = local_hot ? S.moe_meta : to_d0(sh_ghot_off);
    auto* d_ghot_tok = local_hot ? d_ghot_off + tree_pair_cap + 1 : to_d0(sh_ghot_tok);
    auto* d_ghot_grp = local_hot ? d_ghot_tok + tree_pair_cap : to_d0(sh_ghot_grp);
    auto* d_ghot_sgu = local_hot ? d_ghot_grp + tree_pair_cap : to_d0(sh_ghot_sgu);
    auto* d_ghot_sdn = local_hot ? d_ghot_sgu + tree_pair_cap : to_d0(sh_ghot_sdn);
    auto* d_ghot_tpair = local_hot ? d_ghot_sdn + tree_pair_cap : to_d0(sh_ghot_tpair);

    auto stage_next = [&](int first) {
        for (int i = first; i < n_layers; ++i)
            if (layers_[i].is_qsa)
                return gpu_status(prefetch_kv(i, spec.base_pos, spec.base_pos, ps), err);
        return true;
    };
    if (stage_prefix && !stage_next(0)) return false;
    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = layers_[l];
        const bool device_groups = exl3_ && routing.on_device(lw);
        const bool fused_group_build = device_groups && fused_group_build_env &&
            N <= 8 && k_used <= 10;


        // Per-node staged PLE history: node n's conv window is the committed
        // history replayed with its ancestors' norms — same math as the linear
        // verify's sequential ple_token_step chain. Committed hist stays
        // read-only; commit_tree_state advances it along the accepted path.
        if (lw.has_ple) {
            dense_mm(lw.ple_key,   vb_ple_emb_, vb_ple_key_, hc_dim, H);
            dense_mm(lw.ple_value, vb_ple_emb_, vb_ple_val_, H,      H);
            kernels::launch_rms_norm_grouped(vb_ple_key_, static_cast<const float*>(lw.ple_norm_key.ptr),
                                             vb_ple_key_, H, N * hc, hc, eps, ps);
            for (int n = 0; n < N; ++n) {
                float* rrow = vb_R_ + size_t(n) * hc_dim;
                float* krow = vb_ple_key_ + size_t(n) * hc_dim;
                float* vrow = vb_ple_val_ + size_t(n) * H;
                float* grow = vb_ple_gated_ + size_t(n) * hc_dim;
                float* nrow = v_ple_norm_ + size_t(n) * hc_dim;
                kernels::launch_rms_norm_grouped(rrow, static_cast<const float*>(lw.ple_norm_query.ptr),
                                                 d_ple_qry_, H, hc, hc, eps, ps);
                kernels::launch_ple_gate(krow, d_ple_qry_, d_ple_g_, H, hc, ps);
                kernels::launch_ple_mul_gate(vrow, d_ple_g_, grow, H, hc, ps);
                kernels::launch_rms_norm_grouped(grow, static_cast<const float*>(lw.ple_norm_conv.ptr),
                                                 nrow, H, hc, hc, eps, ps);
            }
            // Equal widths can have different branches on replay. A by-value
            // TreeSpec would freeze the capture round's depths and ancestors.
            kernels::launch_tree_ple_conv(d_posids, d_ancmap, kMaxTreeNodes,
                                          vb_R_, vb_ple_gated_, v_ple_norm_, ple_hist_dev_,
                                          static_cast<const float*>(lw.ple_conv1d.ptr), N, hc_dim, ps);
        }

        // Half 1: HC read -> GDN or QSA -> HC write
        kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(lw.hc_attn_norm.ptr), vb_xn_, H, N * hc, hc, eps, ps);
        dense_mm(lw.hc_attn_down,   vb_xn_, vb_lo_,      hc_lr,  hc_dim);
        kernels::launch_gr_down_silu_batch(vb_lo_, N, hc_lr, hc, ps);
        dense_mm(lw.hc_attn_up,     vb_lo_, vb_gate_hc_, hc_dim, hc_lr);
        if (exl3_) {
            kernels::launch_gr_pre_gated_batch_fp16(vb_xn_, vb_gate_hc_, vb_mixed_, e_x, N, H, hc, ps);
        } else {
            kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, N, H, hc, ps);
        }
        dense_mm(lw.hc_attn_inject, vb_xn_, vb_inj_, hc, hc_dim);
        if (lw.is_qsa) {
            const int n_head = static_cast<int>(cfg.head_count);
            const int n_kv   = static_cast<int>(cfg.head_count_kv);
            const int hd     = geometry.attention_head_dim();
            // Raw K/V persist into per-layer buffers (v_qsa_rk_/v_qsa_rv_) so the
            // commit can re-append the accepted path for this layer — vb_kraw_
            // is shared across layers and would only hold the last layer's rows.
            if (exl3_ || !project_qsa_qkv_rows(lw, vb_mixed_, vb_qfull_, v_qsa_rk_[l], v_qsa_rv_[l],
                                               N, n_head * 2 * hd, n_kv * hd, H, ps)) {
                if (exl3_ && pair_projections) {
                    if (!project_exl3_verify_pair(lw.attn_k, lw.attn_v, e_x, v_qsa_rk_[l], v_qsa_rv_[l], e_xr, N, ps, err)) return false;
                } else {
                    if (!proj_mm(lw.attn_k, vb_mixed_, e_x, v_qsa_rk_[l], n_kv * hd, H) || !proj_mm(lw.attn_v, vb_mixed_, e_x, v_qsa_rv_[l], n_kv * hd, H)) return false;
                }
                if (!proj_mm(lw.attn_q, vb_mixed_, e_x, vb_qfull_, n_head * 2 * hd, H)) return false;
            }
            const bool tree_index = kv_int8_ && decode_index_enabled_ && decode_index_valid_ && lw.has_indexer &&
                                    idx_k_cache_[l] && v_idx_qk_[l] && v_idx_q16_ && v_idx_scores_ && v_idx_tiles_;
            const int idx_top_k = std::min(64, int(cfg.indexer_top_k / 32));
            if (tree_index) {
                const auto idx_layout = tree_indexer_layout(lw.idx_k_proj.ptr != nullptr,
                                                            cfg.indexer_head_count, cfg.indexer_key_length,
                                                            kMaxVerifyT);
                if (idx_layout.split_qk) {
                    float* idx_q = v_idx_qk_[l];
                    float* idx_k = idx_q + idx_layout.k_base_offset;
                    if (exl3_ && attention_pair_projections) {
                        if (!project_exl3_verify_pair(lw.idx_q_proj, lw.idx_k_proj, e_x, idx_q, idx_k, e_xr, N, ps, err)) return false;
                    } else if (!proj_mm(lw.idx_q_proj, vb_mixed_, e_x, idx_q, static_cast<int>(idx_layout.q_rows), H) ||
                        !proj_mm(lw.idx_k_proj, vb_mixed_, e_x, idx_k, static_cast<int>(idx_layout.k_rows), H)) return false;
                } else {
                    if (!proj_mm(lw.idx_q_proj, vb_mixed_, e_x, v_idx_qk_[l], static_cast<int>(idx_layout.q_rows + idx_layout.k_rows), H)) return false;
                }
                kernels::launch_qsa_tree_idx_q_norm_rope(
                    v_idx_qk_[l], static_cast<const float*>(lw.idx_q_norm.ptr), v_idx_q16_,
                    static_cast<int>(idx_layout.q_node_stride),
                    static_cast<int>(cfg.rope_dim), d_posids, rope, eps, N, ps);
                kernels::launch_qsa_decode_select_batched(
                    v_idx_q16_, idx_k_cache_[l], v_idx_scores_, (max_seq_ + 31) / 32,
                    v_idx_tiles_, kernels::kMaxSparseTiles, d_posids, N, idx_top_k, ps);
            }
            // Single-pass tree attention: one batched append fills the
            // per-node ancestor table, then one attention launch gathers
            // committed ring rows (pos < base_pos) + each node's ancestors —
            // same byte stream the DFS re-append scratch ring provided, so
            // outputs stay bit-identical to the linear verify rows.
            if (kv_int8_) {
                kernels::launch_qsa_k_norm_rope_append_tree_q8(v_qsa_rk_[l], v_qsa_rv_[l],
                                                                 static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                 v_qsa_anc_k8_, v_qsa_anc_ks_, v_qsa_anc_v8_, v_qsa_anc_vs_,
                                                                 n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                 d_posids, rope, eps, N, ps);
            } else {
                kernels::launch_qsa_k_norm_rope_append_tree(v_qsa_rk_[l], v_qsa_rv_[l],
                                                              static_cast<const float*>(lw.attn_k_norm.ptr),
                                                              v_qsa_anc_k_, v_qsa_anc_v_,
                                                              n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                              d_posids, rope, eps, N, ps);
            }
            kernels::launch_qsa_q_norm_rope_tree(vb_qfull_, static_cast<const float*>(lw.attn_q_norm.ptr),
                                                   vb_qfp16_, n_head, hd, static_cast<int>(cfg.rope_dim),
                                                   d_posids, rope, eps, N, ps);
            if (kv_int8_) {
                if (tree_index) {
                    kernels::launch_qsa_tree_attn_q8_sparse(
                        vb_qfp16_, vb_qfull_,
                        k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                        v_qsa_anc_k8_, v_qsa_anc_ks_, v_qsa_anc_v8_, v_qsa_anc_vs_,
                        d_ancmap, kMaxTreeNodes, -1,
                        v_idx_tiles_, kernels::kMaxSparseTiles, idx_top_k, static_cast<int>(cfg.indexer_top_k),
                        vb_qsa_part_o_, vb_qsa_part_m_, vb_qsa_part_l_,
                        vb_attn_, n_head, n_kv, hd, d_posids, max_seq_,
                        1.0f / std::sqrt(float(hd)), N, ps);
                } else {
                    kernels::launch_qsa_tree_attn_q8(vb_qfp16_, vb_qfull_,
                                                       k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                       v_qsa_anc_k8_, v_qsa_anc_ks_, v_qsa_anc_v8_, v_qsa_anc_vs_,
                                                       d_ancmap, kMaxTreeNodes, -1,
                                                       vb_qsa_part_o_, vb_qsa_part_m_, vb_qsa_part_l_,
                                                       vb_attn_, n_head, n_kv, hd, d_posids, max_seq_,
                                                       1.0f / std::sqrt(float(hd)), N, ps);
                }
            } else {
                if (stage_prefix && !gpu_status(hipStreamWaitEvent(ps, kv_ready_, 0), err)) return false;
                kernels::launch_qsa_tree_attn(vb_qfp16_, vb_qfull_,
                                                stage_prefix ? vb_mix_k_stage_ : k_cache_[l],
                                                stage_prefix ? vb_mix_v_stage_ : v_cache_[l],
                                                v_qsa_anc_k_, v_qsa_anc_v_,
                                                d_ancmap, kMaxTreeNodes, -1,
                                                vb_qsa_part_o_, vb_qsa_part_m_, vb_qsa_part_l_,
                                                vb_attn_, n_head, n_kv, hd, d_posids,
                                                stage_prefix ? spec.base_pos : max_seq_,
                                                1.0f / std::sqrt(float(hd)), N, ps);
                if (stage_prefix && !stage_next(l + 1)) return false;
            }
            if (exl3_) kernels::launch_f32_to_fp16_batch(vb_attn_, e_x, N * n_head * hd, ps);
            if (!proj_mm(lw.attn_output, vb_attn_, e_x, vb_bout_, H, n_head * hd)) return false;
        } else {
            // Single-pass tree GDN: each kernel launch covers all N nodes in
            // topological (node) order; node n reads its parent's staged
            // state/conv window — the same channel/column slice is owned by
            // the same thread/wave across nodes, so staged values are visible.
            // Identical per-node op order to the linear path → bit-identical.
            const int Sd_l = static_cast<int>(cfg.ssm_state_size);
            const size_t st_elems = size_t(Sd_l) * h_v * Sd_l;
            float* st_stag = v_tree_gdn_;
            float* cv_stag = st_stag + size_t(kMaxVerifyT) * st_elems;
            static const bool tree_gdn_fuse = [&] {
                const char* e = std::getenv("UKA_GDN_DECODE_FUSE");
                return e && e[0] != '0';
            }();
            // GGUF TreeWy: closed-form triangular tree recurrence. It avoids
            // materializing every node's [h_v,S,S] state, but its reassociated
            // recurrence is not bitwise identical to the target scan; keep it
            // strictly opt-in and use the bit-identical topological scan by default.
            const bool use_treewy = !mix_ && !exl3_ && treewy_enabled() &&
                                    Sd_l == 128 && (h_v == 32 || h_v == 48) &&
                                    gdn_width_ == (2 * h_k + h_v) * Sd_l;
            const bool fuse_ok = exl3_ && !use_treewy && tree_gdn_fuse && Sd_l == 128 &&
                                 (h_v % h_k) == 0 && gdn_width_ == (2 * h_k + h_v) * Sd_l &&
                                 vb_gdn_ctr_ != nullptr;
            const bool fuse_output = fuse_ok && gdn_decode_fuse_io();
            if (!exl3_ && !(mix_ && lw.ssm_alpha.type == TensorType::F32 &&
                                      lw.ssm_beta.type == TensorType::F32)) {
                // GGUF alpha/beta projections are quantized tensors, unlike the
                // F32 EXL3 fused projection. Transform them with the same
                // softplus/sigmoid kernel as the linear GGUF verify path.
                dense_mm(lw.ssm_alpha, vb_mixed_, vb_alpha_, h_v, H);
                dense_mm(lw.ssm_beta,  vb_mixed_, vb_beta_,  h_v, H);
                kernels::launch_gdn_chunk_alpha_beta_gate(vb_alpha_, static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                          static_cast<const float*>(lw.ssm_a.ptr), vb_beta_, vb_ggate_,
                                                          N, h_v, ps);
            } else if (!fuse_ok) {
                kernels::launch_gdn_fused_ab_gate_batch(static_cast<const float*>(lw.ssm_alpha.ptr),
                                                        static_cast<const float*>(lw.ssm_beta.ptr),
                                                        static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                        static_cast<const float*>(lw.ssm_a.ptr),
                                                        vb_mixed_, vb_beta_, vb_ggate_, h_v, H, N, ps);
            }
            if (!fuse_ok) {
                // Persist the rows used to replay the accepted path.
                const size_t bytes = size_t(N) * h_v * sizeof(float);
                if (!gpu_status(hipMemcpyAsync(v_gdn_gate_[l], vb_ggate_, bytes, hipMemcpyDeviceToDevice, ps), err) ||
                    !gpu_status(hipMemcpyAsync(v_gdn_beta_[l], vb_beta_, bytes, hipMemcpyDeviceToDevice, ps), err))
                    return false;
            }
            if (exl3_ && attention_pair_projections) {
                if (!project_exl3_verify_pair(lw.attn_gate, lw.attn_qkv, e_x, vb_z_, v_gdn_qkv_[l], e_xr, N, ps, err)) return false;
            } else {
                if (!proj_mm(lw.attn_gate, vb_mixed_, e_x, vb_z_, V, H)) return false;
                // The QKV GEMV writes the conv-input rows directly: the old
                // vb_qkv_ -> v_gdn_qkv_ copy is unnecessary since nothing else
                // consumes vb_qkv_.
                if (!proj_mm(lw.attn_qkv, vb_mixed_, e_x, v_gdn_qkv_[l], gdn_width_, H)) return false;
            }
            if (fuse_ok) {
                // Fused: conv+silu+L2 + expanded-layout writes + fused
                // alpha/beta GEMV + gate/beta persist + done_ctr reset in a
                // single launch (bit-identical to the unfused sequence).
                kernels::launch_gdn_tree_verify_prep(
                    parity_pool_ ? gdn_conv_base(l) : gdn_conv_state_[l],
                    cv_stag, v_gdn_qkv_[l],
                    static_cast<const float*>(lw.ssm_conv1d.ptr),
                    v_gdn_exp_[l], d_parent,
                    static_cast<const float*>(lw.ssm_alpha.ptr),
                    static_cast<const float*>(lw.ssm_beta.ptr),
                    vb_mixed_, H,
                    static_cast<const float*>(lw.ssm_dt_bias.ptr),
                    static_cast<const float*>(lw.ssm_a.ptr),
                    v_gdn_gate_[l], v_gdn_beta_[l], vb_gdn_ctr_,
                    N, gdn_width_, h_k, h_v, eps, ps);
            } else if (use_treewy) {
                kernels::launch_treewy_conv(spec,
                    parity_pool_ ? gdn_conv_base(l) : gdn_conv_state_[l],
                    v_gdn_qkv_[l], static_cast<const float*>(lw.ssm_conv1d.ptr),
                    v_gdn_h_[l], eps, ps, h_v);
                float* tw_u = v_gdn_exp_[l];
                float* tw_scratch = tw_u + size_t(N) * V;
                kernels::launch_treewy_gdn_verify(spec, v_gdn_h_[l], v_gdn_gate_[l], v_gdn_beta_[l],
                    parity_pool_ ? gdn_state_base(l) : gdn_state_[l], vb_z_,
                    static_cast<const float*>(lw.ssm_norm.ptr), tw_scratch, tw_u, vb_y_,
                    eps, ps, h_v);
            } else {
                kernels::launch_gdn_conv_silu_l2_tree(
                    parity_pool_ ? gdn_conv_base(l) : gdn_conv_state_[l],
                    cv_stag, v_gdn_qkv_[l],
                    static_cast<const float*>(lw.ssm_conv1d.ptr),
                    (exl3_ || mix_) ? vb_h_ : v_gdn_h_[l], d_parent, gdn_width_, h_k, Sd_l, eps, N, ps);
            }
            if ((exl3_ || mix_) && !fuse_ok && !use_treewy) {
                launch_exl3_expand_qk_batch(vb_h_, v_gdn_exp_[l], h_k, h_v, Sd_l, N, gdn_width_, size_t(Cexp), ps);
                if (!gpu_status(hipMemcpy2DAsync(v_gdn_exp_[l] + 2 * V, size_t(Cexp) * sizeof(float), vb_h_ + 2 * qk,
                                 size_t(gdn_width_) * sizeof(float), size_t(V) * sizeof(float), N, hipMemcpyDeviceToDevice, ps), err)) return false;
            }
            if (fuse_ok) {
                // Fused step+norm: staged-state scan + ticket handoff that
                // applies the output norm/sigmoid in the same launch.
                kernels::launch_gdn_tree_step_norm(
                    parity_pool_ ? gdn_state_base(l) : gdn_state_[l],
                    st_stag,
                    v_gdn_exp_[l], v_gdn_exp_[l] + V, v_gdn_exp_[l] + 2 * V,
                    size_t(Cexp), size_t(Cexp), size_t(Cexp), h_v,
                    v_gdn_gate_[l], v_gdn_beta_[l], vb_z_,
                    static_cast<const float*>(lw.ssm_norm.ptr), vb_y_, vb_gdn_ctr_,
                    d_parent, h_v, h_v, Sd_l, eps, N, ps, fuse_output ? e_x : nullptr, leaf_mask);
            } else if (!use_treewy) {
                kernels::launch_gdn_step_out_norm_tree(
                    parity_pool_ ? gdn_state_base(l) : gdn_state_[l],
                    st_stag,
                    (exl3_ || mix_) ? v_gdn_exp_[l] : v_gdn_h_[l],
                    (exl3_ || mix_) ? v_gdn_exp_[l] + V : v_gdn_h_[l] + qk,
                    (exl3_ || mix_) ? vb_h_ + 2 * qk : v_gdn_h_[l] + 2 * qk,
                    size_t((exl3_ || mix_) ? Cexp : gdn_width_),
                    size_t((exl3_ || mix_) ? Cexp : gdn_width_), size_t(gdn_width_),
                    vb_ggate_, vb_beta_, vb_z_,
                    static_cast<const float*>(lw.ssm_norm.ptr),
                    vb_y_, d_parent, (exl3_ || mix_) ? h_v : h_k, h_v, Sd_l, eps, N, ps, leaf_mask);
            }
                        if (exl3_ && !fuse_output) kernels::launch_f32_to_fp16_batch(vb_y_, e_x, N * V, ps);
            if (!proj_mm(lw.ssm_out, vb_y_, e_x, vb_bout_, H, V)) return false;
        }
        kernels::launch_gr_write_batch(vb_R_, vb_bout_, vb_inj_, N, H, hc, ps);

        // Half 2: HC read -> Router -> grouped dual-GPU MoE -> HC write
        kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(lw.hc_ffn_norm.ptr), vb_xn_, H, N * hc, hc, eps, ps);
        dense_mm(lw.hc_ffn_down, vb_xn_, vb_lo_,      hc_lr,  hc_dim);
        kernels::launch_gr_down_silu_batch(vb_lo_, N, hc_lr, hc, ps);
        dense_mm(lw.hc_ffn_up,   vb_lo_, vb_gate_hc_, hc_dim, hc_lr);
        kernels::launch_gr_pre_gated_batch_fp16(vb_xn_, vb_gate_hc_, vb_mixed_, vb_xfp16_, N, H, hc, ps);

        const bool grouped = !exl3_ && vb_routed_groups_ && N > 1 && N <= kernels::RoutedMoeGroups::max_rows &&
            kernels::supports_grouped_routed_moe(
                lw.exp_gate_type, lw.exp_up_type, lw.exp_down_type, H, FFN, k_used, n_exp);
        const bool host_routes = expert_aware_ || (!mix_ && (save_profile_ || !grouped));
        auto* route_ids = grouped ? vb_routed_ids_ : v_to_d0(vs_rids_);
        auto* route_weights = grouped ? vb_routed_weights_ : v_to_d0(vs_rw_);
        const bool fused_router = dense_kernel == DenseRows::Gemv &&
            std::getenv("UKA_NO_ROUTER16_FUSED") == nullptr &&
            lw.ffn_gate_inp.type == TensorType::F32 && n_exp == 512 && H == 2560 &&
            N >= 1 && N <= 8 && k_used <= 32 && vb_router_ctr_ != nullptr;
        if (fused_router) {
            kernels::launch_router16_fused(static_cast<const float*>(lw.ffn_gate_inp.ptr),
                                           vb_mixed_, vb_rlogits_, route_ids, route_weights,
                                           vb_router_ctr_, N, k_used, ps);
        } else {
            dense_mm(lw.ffn_gate_inp, vb_mixed_, vb_rlogits_, n_exp, H);
            kernels::launch_router_top10_batch(vb_rlogits_, route_ids, route_weights, N, n_exp, k_used, ps);
        }
        if (!exl3_) {
            kernels::launch_quantize_q8_1(vb_mixed_, vb_xq8_1_, N * H, ps);
            if (grouped && host_routes) {
                if (!gpu_status(hipMemcpyAsync(vs_rids_, route_ids, size_t(N) * k_used * sizeof(int32_t),
                               hipMemcpyDeviceToHost, ps), err)) return false;
            }
        }
        if (device_groups) {
            // Native replay can publish both inputs directly from the router
            // queue. The existing build event fans out to both expert queues.
            const auto build_stream = native_backend ? ps : xs;
            hipError_t st = hipSuccess;
            if (!native_backend) {
                st = hipEventRecord(ev_primary_, ps);
                if (st == hipSuccess)
                    st = hipStreamWaitEvent(xs, ev_primary_, 0);
            }
            if (st == hipSuccess)
                st = hipMemcpyAsync(sh_x_fp16, vb_xfp16_, size_t(N) * H * sizeof(__half),
                                    hipMemcpyDeviceToHost, build_stream);
            if (st == hipSuccess) {
                if (fused_group_build) {
                    st = launch_exl3_tree_moe_group_build_fused(
                        route_ids, N, k_used, n_exp, lw.m1_hot_slot, lw.m1_experts,
                        tree_splits, tree_pair_cap,
                        d_hot_e, d_ghot_off, d_ghot_tok,
                        d_ghot_grp, d_ghot_sgu, d_ghot_sdn,
                        d_ghot_tpair,
                        to_d0(sh_cold_e), to_d0(sh_gcold_off), to_d0(sh_gcold_tok),
                        to_d0(sh_gcold_grp), to_d0(sh_gcold_sgu), to_d0(sh_gcold_sdn),
                        to_d0(sh_gcold_tpair), to_d0(sh_flags), tree_counts_d,
                        to_d0(sh_counts), build_stream);
                } else {
                    st = launch_exl3_tree_moe_group_build(
                        route_ids, N, k_used, n_exp, lw.m1_hot_slot, lw.m1_experts,
                        tree_splits, tree_pair_cap,
                        d_hot_e, d_ghot_off, d_ghot_tok,
                        d_ghot_grp, d_ghot_sgu, d_ghot_sdn,
                        d_ghot_tpair,
                        to_d0(sh_cold_e), to_d0(sh_gcold_off), to_d0(sh_gcold_tok),
                        to_d0(sh_gcold_grp), to_d0(sh_gcold_sgu), to_d0(sh_gcold_sdn),
                        to_d0(sh_gcold_tpair), to_d0(sh_flags), tree_counts_d,
                        to_d0(sh_counts), S.moe_scratch, tree_build_scratch_ints, build_stream);
                }
            }
            if (st == hipSuccess)
                st = hipEventRecord(ev_tree_build_, build_stream);
            if (!gpu_status(st, err)) return false;
        }
        if (host_routes && !device_groups && !gpu_status(hipEventRecord(ev_primary_, ps), err)) return false;
        dense_mm(lw.hc_ffn_inject, vb_xn_, vb_inj_, hc, hc_dim);
        const bool sh_gate_uka = !exl3_ && lw.ffn_gate_shexp.type == TensorType::UKA_Q8;
        const bool sh_up_uka   = !exl3_ && lw.ffn_up_shexp.type == TensorType::UKA_Q8;
        if (sh_gate_uka && sh_up_uka) {
            if (N == 1) {
                kernels::launch_shared_gate_up_swiglu_uka_q8(
                    lw.ffn_gate_shexp.ptr, lw.ffn_up_shexp.ptr, vb_mixed_, vb_sh_g_, FFN, H, ps);
            } else {
                kernels::launch_shared_gate_up_swiglu_uka_q8_exact_tN(
                    lw.ffn_gate_shexp.ptr, lw.ffn_up_shexp.ptr, vb_mixed_, vb_sh_g_, N, FFN, H, ps);
            }
        } else {
            if (exl3_ && pair_projections) {
                if (!project_exl3_verify_pair(lw.ffn_gate_shexp, lw.ffn_up_shexp, vb_xfp16_, vb_sh_g_, vb_sh_u_, e_xr, N, ps, err)) return false;
            } else {
                if (!proj_mm(lw.ffn_gate_shexp, vb_mixed_, vb_xfp16_, vb_sh_g_, FFN, H) || !proj_mm(lw.ffn_up_shexp, vb_mixed_, vb_xfp16_, vb_sh_u_, FFN, H)) return false;
            }
            // A fused SwiGLU+fp16-cast variant was measured NOT bit-identical to
            // swiglu+f32_to_fp16 in practice, so use the same unfused pair as
            // the linear path.
            kernels::launch_swiglu(vb_sh_g_, vb_sh_u_, vb_sh_g_, N * FFN, ps);
        }
        if (exl3_) kernels::launch_f32_to_fp16_batch(vb_sh_g_, e_x, N * FFN, ps);
        if (!proj_mm(lw.ffn_down_shexp, vb_sh_g_, e_x, vb_sh_out_, H, FFN)) return false;
        kernels::launch_shared_gate_scale_batch(vb_mixed_, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), vb_sh_out_, N, H, ps);
        if (host_routes && !device_groups && !gpu_status(hipEventSynchronize(ev_primary_), err)) return false;

        if (mix_) {
            record_mix_experts(l, vb_mixed_, route_ids, route_weights, vb_sh_out_, N, ps);
            kernels::launch_gr_write_batch(vb_R_, vb_sh_out_, vb_inj_, N, H, hc, ps);
        } else if (!exl3_) {
            if (host_routes) {
                for (int t = 0; t < N; ++t) {
                    for (int j = 0; j < k_used; ++j) {
                        const int eid = vs_rids_[t * k_used + j];
                        if (eid < 0 || eid >= n_exp) continue;
                        ++expert_counts_[size_t(l) * n_exp + eid];
                        if (expert_aware_) ea_node_sets_[t].set(eid);
                    }
                }
            }
            auto* hot_out = reinterpret_cast<__half*>(vb_hot_out_);
            if (grouped) {
                kernels::launch_grouped_routed_moe(
                    lw.exp_gate_type, lw.exp_up_type, lw.exp_down_type,
                    lw.hot_gate_vram, lw.hot_up_vram, lw.hot_down_vram,
                    lw.exp_gate_stride, lw.exp_up_stride, lw.exp_down_stride,
                    route_ids, route_weights, vb_xq8_1_, vb_xfp16_,
                    vb_routed_groups_, vb_hot_inter_, vb_routed_down_, hot_out, N, ps);
            } else {
                dispatch_gguf_device_experts(lw, v_to_d0(vs_rids_), v_to_d0(vs_rw_),
                    vb_xq8_1_, vb_xfp16_, vb_hot_inter_, hot_out,
                    H, FFN, k_used, ps, N, n_exp);
            }
            kernels::launch_moe_combine_and_gr_write_batch(
                vb_sh_out_, hot_out, nullptr, nullptr, vb_inj_, vb_R_, N, H, hc, ps);
        } else {

        if (device_groups) {
            const bool cold_device = lw.m1_has_cold;
            if (cold_device) {
                if (!gpu_status(hipSetDevice(rt_.helper().id), err)) return false;
                auto cscratch = reinterpret_cast<_Float16*>(vc_inter_);
                hipError_t st = hipStreamWaitEvent(hs, ev_tree_build_, 0);
                if (st == hipSuccess)
                    st = launch_exl3_moe_grouped_gate_up_swiglu(
                        to_d1(sh_cold_e), to_d1(sh_gcold_off), to_d1(sh_gcold_tok),
                        to_d1(sh_gcold_grp), to_d1(sh_gcold_sgu), tree_pair_cap, tree_pair_cap,
                        tree_smax_gu, FFN, reinterpret_cast<const _Float16*>(to_d1(sh_x_fp16)),
                        cscratch, hs, N, exl3_low_rates_only_,
                        to_d1(sh_counts) + kExl3TreeMoeColdGroups,
                        to_d1(sh_counts) + kExl3TreeMoeColdPairs,
                        lw.exl3_gate_up_rate_x2, exl3_mixed_format_);
                if (st == hipSuccess)
                    st = launch_exl3_moe_grouped_down_weighted(
                        to_d1(sh_cold_e), to_d1(sh_gcold_off), to_d1(sh_gcold_grp),
                        to_d1(sh_gcold_sdn), tree_pair_cap, tree_pair_cap, tree_smax_dn,
                        H, cscratch, to_d1(sh_gcold_tpair), v_to_d1(vs_rw_), N, k_used,
                        to_d1(sh_cold_out), hs, exl3_low_rates_only_,
                        to_d1(sh_counts) + kExl3TreeMoeColdGroups,
                        lw.exl3_down_rate_x2, exl3_mixed_format_);
                if (st == hipSuccess)
                    st = hipEventRecord(ev_tree_cold_, hs);
                const auto restore = hipSetDevice(rt_.primary().id);
                if (!gpu_status(st, err) || !gpu_status(restore, err)) return false;
            }

            auto hscratch = reinterpret_cast<_Float16*>(vb_hot_inter_);
            hipError_t st = hipStreamWaitEvent(xs, ev_tree_build_, 0);
            if (st == hipSuccess)
                st = launch_exl3_moe_grouped_gate_up_swiglu(
                    d_hot_e, d_ghot_off, d_ghot_tok,
                    d_ghot_grp, d_ghot_sgu, tree_pair_cap, tree_pair_cap,
                    tree_smax_gu, FFN, reinterpret_cast<const _Float16*>(vb_xfp16_),
                    hscratch, xs, N, exl3_low_rates_only_,
                    tree_counts_d + kExl3TreeMoeHotGroups,
                    tree_counts_d + kExl3TreeMoeHotPairs,
                    lw.exl3_gate_up_rate_x2, exl3_mixed_format_);
            if (st == hipSuccess)
                st = launch_exl3_moe_grouped_down_weighted(
                    d_hot_e, d_ghot_off, d_ghot_grp,
                    d_ghot_sdn, tree_pair_cap, tree_pair_cap, tree_smax_dn,
                    H, hscratch, d_ghot_tpair, v_to_d0(vs_rw_), N, k_used,
                    vb_hot_out_, xs, exl3_low_rates_only_,
                    tree_counts_d + kExl3TreeMoeHotGroups,
                    lw.exl3_down_rate_x2, exl3_mixed_format_);
            if (st == hipSuccess)
                st = hipEventRecord(ev_tree_hot_, xs);
            if (st == hipSuccess)
                st = hipStreamWaitEvent(ps, ev_tree_hot_, 0);
            if (st == hipSuccess && cold_device)
                st = hipStreamWaitEvent(ps, ev_tree_cold_, 0);
            if (!gpu_status(st, err)) return false;

            kernels::launch_f32_to_fp16_batch(vb_hot_out_, hot16, N * H, ps);
            if (cold_device)
                kernels::launch_f32_to_fp16_batch(to_d0(sh_cold_out), cold16, N * H, ps);
            kernels::launch_moe_combine_and_gr_write_batch(vb_sh_out_, hot16, cold16,
                                                           to_d0(sh_flags), vb_inj_, vb_R_, N, H, hc, ps);
        } else {
        int tok_khot[kMaxVerifyT], tok_kcold[kMaxVerifyT];
        int n_hot_t = 0, n_cold_t = 0;
        for (int t = 0; t < N; ++t) {
            int kh = 0, kc = 0;
            for (int j = 0; j < k_used; ++j) {
                const int eid = vs_rids_[t * k_used + j];
                const float w = vs_rw_[t * k_used + j];
                if (eid < 0 || eid >= n_exp) continue;
                ++expert_counts_[size_t(l) * n_exp + eid];
                if (expert_aware_) ea_node_sets_[t].set(eid);
                if (lw.hot_slot[eid] >= 0) {
                    sh_hot_e[t * k_used + kh] = lw.exl3_experts[eid];
                    sh_hot_w[t * k_used + kh] = w;
                    ++kh;
                } else {
                    sh_cold_e[t * k_used + kc] = lw.exl3_experts[eid];
                    sh_cold_w[t * k_used + kc] = w;
                    ++kc;
                }
            }
            tok_khot[t] = kh;
            tok_kcold[t] = kc;
            if (kh) ++n_hot_t;
            if (kc) ++n_cold_t;
        }
        if (expert_trace_fp_) {
            std::fprintf(expert_trace_fp_, "verify,%d,%d,%d,%d,%d,%d,%d,", cur_pos_, N, l, n_hot_t, n_cold_t, n_hot_t, n_cold_t);
            for (int t = 0; t < N; ++t) {
                for (int j = 0; j < k_used; ++j) {
                    const int eid = vs_rids_[t * k_used + j];
                    if (eid >= 0 && eid < n_exp)
                        std::fprintf(expert_trace_fp_, "%s%d", (t == 0 && j == 0) ? "" : ";", eid);
                }
            }
            std::fputc('\n', expert_trace_fp_);
        }

        int gh = 0, ph = 0, gc = 0, pc = 0;
        int gh_smax_gu = 0, gh_smax_dn = 0, gc_smax_gu = 0, gc_smax_dn = 0;
        if (routing.grouped) {
            int n_act = 0, n_p = 0;
            for (int t = 0; t < N; ++t) {
                for (int j = 0; j < k_used; ++j) {
                    const int eid = vs_rids_[t * k_used + j];
                    if (eid < 0 || eid >= n_exp) continue;
                    const bool hot = lw.hot_slot[eid] >= 0;
                    const int key = (eid << 5) | (hot ? 16 : 0) |
                                    split_class[hot ? tok_khot[t] : tok_kcold[t]];
                    if (b_head[key] < 0) b_active[n_act++] = key;
                    b_tok[n_p] = t;
                    b_jdx[n_p] = j;
                    b_next[n_p] = b_head[key];
                    b_head[key] = n_p++;
                }
            }
            for (int i = 0; i < N * k_used; ++i) {
                sh_ghot_tpair[i] = -1;
                sh_gcold_tpair[i] = -1;
            }
            sh_ghot_off[0] = 0;
            sh_gcold_off[0] = 0;
            for (int ai = 0; ai < n_act; ++ai) {
                const int key = b_active[ai];
                int idx = b_head[key];
                b_head[key] = -1;
                const bool hot = (key >> 4) & 1;
                const int eid = key >> 5;
                const int cnt = key & 15;
                const int sgu = gu_splits[cnt];
                const int sdn = down_splits[cnt];
                Exl3Expert* ge  = hot ? sh_hot_e       : sh_cold_e;
                int32_t* goff   = hot ? sh_ghot_off    : sh_gcold_off;
                int32_t* gtok   = hot ? sh_ghot_tok    : sh_gcold_tok;
                int32_t* ggrp   = hot ? sh_ghot_grp    : sh_gcold_grp;
                int32_t* gsgu   = hot ? sh_ghot_sgu    : sh_gcold_sgu;
                int32_t* gsdn   = hot ? sh_ghot_sdn    : sh_gcold_sdn;
                int32_t* tpair  = hot ? sh_ghot_tpair  : sh_gcold_tpair;
                int& G = hot ? gh : gc;
                int& P = hot ? ph : pc;
                while (idx >= 0) {
                    const int g = G++;
                    ge[g] = lw.exl3_experts[eid];
                    gsgu[g] = sgu;
                    gsdn[g] = sdn;
                    for (int r = 0; r < 32 && idx >= 0; ++r) {
                        const int t = b_tok[idx];
                        gtok[P] = t;
                        ggrp[P] = g;
                        tpair[t * k_used + b_jdx[idx]] = P++;
                        idx = b_next[idx];
                    }
                    goff[G] = P;
                }
                if (hot) {
                    gh_smax_gu = std::max(gh_smax_gu, sgu);
                    gh_smax_dn = std::max(gh_smax_dn, sdn);
                } else {
                    gc_smax_gu = std::max(gc_smax_gu, sgu);
                    gc_smax_dn = std::max(gc_smax_dn, sdn);
                }
            }
        }
        if (n_cold_t > 0) {
            if (!rt_.has_helper()) { err = "EXL3 cold experts require the 8060S helper"; return false; }
            // vb_xfp16_ is private to the primary VM. Publish the rows to
            // shared GTT on their owner before switching to the helper.
            if (!gpu_status(hipMemcpy(sh_x_fp16, vb_xfp16_, size_t(N) * H * sizeof(__half),
                                      hipMemcpyDeviceToHost), err) ||
                !gpu_status(hipSetDevice(rt_.helper().id), err)) return false;
            if (routing.grouped) {
                auto cscratch = reinterpret_cast<_Float16*>(vc_inter_);
                hipError_t st = launch_exl3_moe_grouped_gate_up_swiglu(
                    to_d1(sh_cold_e), to_d1(sh_gcold_off), to_d1(sh_gcold_tok),
                    to_d1(sh_gcold_grp), to_d1(sh_gcold_sgu), gc, pc, gc_smax_gu,
                    FFN, reinterpret_cast<const _Float16*>(to_d1(sh_x_fp16)),
                    cscratch, hs, N, exl3_low_rates_only_, nullptr, nullptr,
                    lw.exl3_gate_up_rate_x2, exl3_mixed_format_);
                if (st == hipSuccess)
                    st = launch_exl3_moe_grouped_down_weighted(
                        to_d1(sh_cold_e), to_d1(sh_gcold_off), to_d1(sh_gcold_grp),
                        to_d1(sh_gcold_sdn), gc, pc, gc_smax_dn, H, cscratch,
                        to_d1(sh_gcold_tpair), v_to_d1(vs_rw_), N, k_used,
                        to_d1(sh_cold_out), hs, exl3_low_rates_only_, nullptr,
                        lw.exl3_down_rate_x2, exl3_mixed_format_);
                if (!gpu_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
            } else {
                auto cscratch = reinterpret_cast<_Float16*>(h8060_inter_);
                for (int t = 0; t < N; ++t) {
                    if (!tok_kcold[t]) continue;
                    hipError_t st = launch_exl3_moe_gate_up_swiglu(
                        to_d1(sh_cold_e + t * k_used), tok_kcold[t], FFN,
                        reinterpret_cast<const _Float16*>(to_d1(sh_x_fp16) + size_t(t) * H), cscratch, hs, exl3_low_rates_only_, exl3_mixed_format_);
                    if (st == hipSuccess)
                        st = launch_exl3_moe_down_weighted(
                            to_d1(sh_cold_e + t * k_used), tok_kcold[t], H, cscratch,
                            to_d1(sh_cold_w + t * k_used), to_d1(sh_cold_out) + size_t(t) * H, hs, exl3_low_rates_only_, exl3_mixed_format_);
                    if (!gpu_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                }
            }
            if (!gpu_status(hipSetDevice(rt_.primary().id), err)) return false;
        }

        if (n_hot_t > 0) {
            if (routing.grouped) {
                auto hscratch = reinterpret_cast<_Float16*>(vb_hot_inter_);
                hipError_t st = launch_exl3_moe_grouped_gate_up_swiglu(
                    to_d0(sh_hot_e), to_d0(sh_ghot_off), to_d0(sh_ghot_tok),
                    to_d0(sh_ghot_grp), to_d0(sh_ghot_sgu), gh, ph, gh_smax_gu,
                    FFN, reinterpret_cast<const _Float16*>(vb_xfp16_),
                    hscratch, ps, N, exl3_low_rates_only_, nullptr, nullptr,
                    lw.exl3_gate_up_rate_x2, exl3_mixed_format_);
                if (st == hipSuccess)
                    st = launch_exl3_moe_grouped_down_weighted(
                        to_d0(sh_hot_e), to_d0(sh_ghot_off), to_d0(sh_ghot_grp),
                        to_d0(sh_ghot_sdn), gh, ph, gh_smax_dn, H, hscratch,
                        to_d0(sh_ghot_tpair), v_to_d0(vs_rw_), N, k_used,
                        vb_hot_out_, ps, exl3_low_rates_only_, nullptr,
                        lw.exl3_down_rate_x2, exl3_mixed_format_);
                if (!gpu_status(st, err)) return false;
            } else {
                auto hscratch = reinterpret_cast<_Float16*>(d_hot_inter_);
                for (int t = 0; t < N; ++t) {
                    if (!tok_khot[t]) continue;
                    hipError_t st = launch_exl3_moe_gate_up_swiglu(
                        to_d0(sh_hot_e + t * k_used), tok_khot[t], FFN,
                        reinterpret_cast<const _Float16*>(vb_xfp16_ + size_t(t) * H), hscratch, ps, exl3_low_rates_only_, exl3_mixed_format_);
                    if (st == hipSuccess)
                        st = launch_exl3_moe_down_weighted(
                            to_d0(sh_hot_e + t * k_used), tok_khot[t], H, hscratch,
                            to_d0(sh_hot_w + t * k_used), vb_hot_out_ + size_t(t) * H, ps, exl3_low_rates_only_, exl3_mixed_format_);
                    if (!gpu_status(st, err)) return false;
                }
            }
        }

        if (n_cold_t > 0 && !gpu_status(hipStreamSynchronize(hs), err)) return false;

        // Shared-expert + inject results must land before the combine.
        if (n_hot_t > 0)
            kernels::launch_f32_to_fp16_batch(vb_hot_out_, hot16, N * H, ps);
        if (n_cold_t > 0)
            kernels::launch_f32_to_fp16_batch(to_d0(sh_cold_out), cold16, N * H, ps);
        for (int t = 0; t < N; ++t)
            sh_flags[t] = (tok_khot[t] > 0 ? 1 : 0) | (tok_kcold[t] > 0 ? 2 : 0);
        kernels::launch_moe_combine_and_gr_write_batch(vb_sh_out_, hot16, cold16,
                                                       to_d0(sh_flags), vb_inj_, vb_R_, N, H, hc, ps);
        }
        }
        if (!gpu_status(dbg_dump_r("tree", l, "ffn", vb_R_, N, hc_dim, ps), err)) return false;
        if (dflash2_.is_loaded() ||
            (dfly2_ckpt_.loaded && dfly2_ckpt_.cfg.has_tap_fusion)) {
            const int dslot = dflash2_.tap_slot_for_layer(l);
            if (dslot >= 0) {
                kernels::launch_dflash2_stream_mean(vb_R_, v_dflash_cap_, N, H, dslot, spec_tap_count(), ps);
            }
        }
    }

    // Final HC collapse -> LM Head -> per-node argmax.
    if (!gpu_status(hipMemcpyAsync(v_R_out_, vb_R_, size_t(N) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;
    kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(w_out_hc_norm_.ptr), vb_xn_, H, N * hc, hc, eps, ps);
    dense_mm(w_out_hc_down_, vb_xn_, vb_lo_,     hc_lr,  hc_dim);
    kernels::launch_gr_down_silu_batch(vb_lo_, N, hc_lr, hc, ps);
    dense_mm(w_out_hc_up_,   vb_lo_, vb_gate_hc_, hc_dim, hc_lr);
    if (exl3_) {
        kernels::launch_gr_pre_gated_batch_fp16(vb_xn_, vb_gate_hc_, vb_mixed_, e_x, N, H, hc, ps);
    } else {
        kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, N, H, hc, ps);
    }
    return true;
    };

    auto& graph = tree_graphs_[N][parity_pool_ ? gdn_parity_ : 0];
    const bool use_index = kv_int8_ && decode_index_enabled_ && decode_index_valid_;
    if (graph_eligible && graph.capture_attempted && graph.use_index != use_index) {
        if (graph.exec && !gpu_status(hipGraphExecDestroy(graph.exec), err)) return false;
        graph = {};
    }
    if (graph_eligible && !graph.capture_attempted) {
        graph.capture_attempted = true;
        graph.use_index = use_index;
        if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) == hipSuccess) {
            const bool recorded = record();
            hipGraph_t captured = nullptr;
            const auto status = hipStreamEndCapture(ps, &captured);
            if (recorded && status == hipSuccess && captured) {
                if (hipGraphInstantiate(&graph.exec, captured, nullptr, nullptr, 0) != hipSuccess)
                    graph.exec = nullptr;
            }
            if (captured) hipGraphDestroy(captured);
            if (!recorded) return false;
        }
        std::fprintf(stderr, "[uka] Tree verify width %d: %s\n", N,
                     graph.exec ? "HIP graph ready" : "HIP graph unavailable, using direct launches");
    }
    if (graph_eligible && graph.exec) {
        if (!gpu_status(hipGraphLaunch(graph.exec, ps), err)) return false;
    } else if (!record()) {
        return false;
    }
    if (!record_verify_head(e_x, e_xr, N, H, v_to_d0(vs_preds_), ps, err, true)) return false;
    if (mix_) {
        if (!gpu_status(hipStreamSynchronize(ps), err) || !check_mix(err)) return false;
    } else {
        if (!wait_tree_predictions(ps, err)) return false;
    }

    out_preds.resize(N);
    for (int i = 0; i < N; ++i) out_preds[i] = vs_preds_[i];
    if (expert_aware_) expert_refresh_step_union(N);
    return true;
}

bool UkaEngine::wait_tree_predictions(hipStream_t ps, std::string& err) {
    if (!gpu_status(hipEventRecord(ev_primary_, ps), err)) return false;
    hipError_t status;
    while ((status = hipEventQuery(ev_primary_)) == hipErrorNotReady) _mm_pause();
    return gpu_status(status, err);
}

// Replay the accepted path (spec.path_indices[0..n_keep-1], root first) into
// every committed structure. All writes are exact-replay kernels that consume
// the tentative values computed by verify_tree_exl3.
bool UkaEngine::commit_tree_state(const TreeSpec& spec, int n_keep, int pos0,
                                  hipStream_t ps, std::string& err) {
    const auto& cfg = model_.config();
    const auto rope = cfg.rope_params();
    const ModelGeometry geometry(cfg);
    const int hc_dim   = geometry.hc_width();
    const int n_layers = static_cast<int>(cfg.block_count);
    const int h_v      = geometry.value_heads();
    const int n_kv     = static_cast<int>(cfg.head_count_kv);
    const int hd       = geometry.attention_head_dim();
    const float eps    = cfg.rms_eps;

    const bool pooled = parity_pool_ && gdn_commit_stream_;
    hipStream_t cs = ps;
    if (pooled) {
        cs = gdn_commit_stream_;
        if (!gpu_status(hipEventSynchronize(ev_gdn_commit_), err) ||
            !gpu_status(hipEventRecord(ev_gdn_pre_, ps), err) ||
            !gpu_status(hipStreamWaitEvent(cs, ev_gdn_pre_, 0), err)) return false;
    }

    if (ple_hist_dev_ && !cfg.disable_ple) {
        kernels::launch_tree_ple_commit(spec, n_keep, v_ple_norm_, ple_hist_dev_,
                                        nullptr, hc_dim, cs);
    }
    // Commit positions pos0+r for the accepted path (reused by QSA re-append).
    // vs_commit_pos_ is commit-private: vs_posids_ is rewritten by the next
    // step's verify on the host while this commit's kernels may still be in
    // flight on cs. The event sync guarantees the previous commit's kernels
    // finished reading the buffer before we overwrite it.
    for (int r = 0; r < n_keep; ++r) vs_commit_pos_[r] = pos0 + r;
    const int32_t* d_posids = reinterpret_cast<const int32_t*>(
        static_cast<uint8_t*>(vs_d0_) + (reinterpret_cast<uintptr_t>(vs_commit_pos_) -
                                         reinterpret_cast<uintptr_t>(v_shared_.host_ptr)));

    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = layers_[l];
        if (lw.is_qsa) {
            // Re-append the accepted nodes' raw KV into the committed ring at
            // pos0+r — the append kernel is deterministic, so the committed
            // values are bit-identical to what the linear path would write.
            for (int r = 0; r < n_keep; ++r) {
                const int node = spec.path_indices[r];
                const size_t o_kv = size_t(node) * n_kv * hd;
                if (kv_int8_) {
                    kernels::launch_qsa_k_norm_rope_append_q8(v_qsa_rk_[l] + o_kv, v_qsa_rv_[l] + o_kv,
                                                              static_cast<const float*>(lw.attn_k_norm.ptr),
                                                              k_cache_q8_[l], k_scale_q8_[l],
                                                              v_cache_q8_[l], v_scale_q8_[l],
                                                              n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                              d_posids + r, max_seq_, rope, eps, cs);
                    if (decode_index_enabled_ && lw.has_indexer && idx_k_cache_[l] && v_idx_qk_[l]) {
                        const auto idx_layout = tree_indexer_layout(lw.idx_k_proj.ptr != nullptr,
                                                                    cfg.indexer_head_count, cfg.indexer_key_length,
                                                                    kMaxVerifyT);
                        kernels::launch_qsa_decode_pool_key(
                            v_idx_qk_[l] + tree_indexer_k_offset(idx_layout, size_t(node)),
                            static_cast<const float*>(lw.idx_k_norm.ptr), idx_k_cache_[l],
                            d_posids + r, static_cast<int>(cfg.rope_dim), rope, eps, cs);
                    }
                } else {
                    kernels::launch_qsa_k_norm_rope_append(v_qsa_rk_[l] + o_kv, v_qsa_rv_[l] + o_kv,
                                                           static_cast<const float*>(lw.attn_k_norm.ptr),
                                                           k_cache_[l], v_cache_[l],
                                                           n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                           d_posids + r, max_seq_, rope, eps, cs);
                }
            }
        } else {
            // Replay the accepted path with the same sequential kernels from
            // the persisted per-layer inputs — bit-identical to the staged
            // states, so no per-layer staging is needed.
            const int Sd  = static_cast<int>(cfg.ssm_state_size);
            const int h_k = geometry.key_heads();
            const float* st_in;  float* st_out;
            const float* cv_in;  float* cv_out;
            if (pooled) {
                st_in  = gdn_state_base(l); st_out = gdn_state_stag(l);
                cv_in  = gdn_conv_base(l);  cv_out = gdn_conv_stag(l);
            } else {
                st_in = st_out = gdn_state_[l];
                cv_in = cv_out = gdn_conv_state_[l];
            }
            const bool use_treewy = !mix_ && !exl3_ && treewy_enabled() &&
                                    Sd == 128 && (h_v == 32 || h_v == 48) &&
                                    gdn_width_ == (2 * h_k + h_v) * Sd;
            if (use_treewy) {
                // TreeWy retains the packed rows, innovations, and triangular
                // coefficients for every layer. One closed-form commit installs
                // the whole accepted root->terminal path; unlike the EXL3 replay
                // this does not recompute each node's full recurrent state.
                const int terminal = spec.path_indices[n_keep - 1];
                const int V = h_v * Sd;
                const float* packed = v_gdn_h_[l];
                const float* tw_u = v_gdn_exp_[l];
                const float* tw_scratch = tw_u + size_t(spec.n_nodes) * V;
                if (pooled) {
                    kernels::launch_treewy_commit_conv_ooc(spec, terminal, cv_in, cv_out,
                                                           v_gdn_qkv_[l], cs, h_v);
                    kernels::launch_treewy_gdn_commit_state_ooc(spec, terminal, packed, tw_scratch, tw_u,
                                                                st_in, st_out, cs, h_v);
                } else {
                    kernels::launch_treewy_commit_conv(spec, terminal, cv_out,
                                                       v_gdn_qkv_[l], cs, h_v);
                    kernels::launch_treewy_gdn_commit_state(spec, terminal, packed, tw_scratch, tw_u,
                                                            st_out, cs, h_v);
                }
            } else {
                // EXL3 verify saves expanded Q/K/V, while GGUF saves packed rows.
                kernels::launch_gdn_commit_replay(
                    spec, n_keep, st_in, st_out, cv_in, cv_out,
                    v_gdn_qkv_[l], static_cast<const float*>(lw.ssm_conv1d.ptr),
                    (exl3_ || mix_) ? v_gdn_exp_[l] : v_gdn_h_[l], v_gdn_gate_[l], v_gdn_beta_[l],
                    vb_z_, static_cast<const float*>(lw.ssm_norm.ptr), vb_h_, vb_y_,
                    gdn_width_, h_k, h_v, Sd, eps, bool(exl3_ || mix_), cs);
            }
        }
    }

    if (pooled) {
        if (!gpu_status(hipEventRecord(ev_gdn_commit_, cs), err)) return false;
        // The staging slot now holds the committed state: flip so the next
        // verify/decode sees it as the new base.
        gdn_parity_ ^= 1;
    }
    for (int r = 0; r < n_keep; ++r) {
        ple_prev_[0] = ple_prev_[1];
        ple_prev_[1] = spec.tokens[spec.path_indices[r]];
    }
    cur_pos_ = pos0 + n_keep;
    return true;
}

bool UkaEngine::calibrate_tree_evict(const std::vector<int32_t>& context, std::string& err) {
    const auto set = tree_evict_set();
    const auto budgets = tree_evict_verify_nodes(set);
    const int draft_depth = std::min(budgets.back() - 1, dflash2_.max_draft_tokens());
    const bool short_grid = context.size() == 8192;
    const bool long_grid = set == TreeEvictSet::Compact &&
        (context.size() == 16384 || context.size() == 32768 ||
         context.size() == 65536 || context.size() == 131072);
    if (!tree_spec_ || tree_evict_ || use_host_sampling() || expert_aware_ ||
        (!short_grid && !long_grid) || context.size() + budgets.back() > size_t(max_seq_) ||
        cur_pos_ != 0) {
        err = "Tree calibration requires fresh fixed greedy EXL3 tree mode and an 8K context "
              "(or 16K, 32K, 64K, 128K in compact mode), with room for one verification round";
        return false;
    }
    if (!gpu_status(hipSetDevice(rt_.primary().id), err)) return false;
    const auto stream = rt_.primary_stream();
    if (!ensure_tree_scratch(err) || !dflash2_.pre_capture_per_N(context.front(), stream, err, budgets,
                                  set != TreeEvictSet::Legacy)) return false;

    static_assert(kTreeEvictWideNodes.back() <= kMaxVerifyT &&
                  kTreeEvictWideNodes.back() <= DFlash2Drafter::kMaxBlockRows);
    auto params = dfork_.params();
    DForkTreeBuilder builder(params);
    std::vector<int32_t> predictions;
    using Clock = std::chrono::steady_clock;
    auto ms = [](auto elapsed) { return std::chrono::duration<double, std::milli>(elapsed).count(); };

    const int context_end = static_cast<int>(context.size());
    int previous = 0;
    for (int ctx = short_grid ? 0 : 16384; ctx <= context_end;
         ctx = short_grid ? ctx + 1024 : ctx * 2) {
        int32_t anchor = context.front();
        if (ctx != 0) {
            const std::vector<int32_t> chunk(context.begin() + previous, context.begin() + ctx);
            if (!prefill_tokens(chunk, anchor, err)) return false;
            previous = ctx;
        }
        for (int trial = 0; trial < 25; ++trial) {
            for (size_t j = 0; j < budgets.size(); ++j) {
                const int nodes = budgets[(trial + j) % budgets.size()];
                int32_t tokens[kMaxVerifyT - 1][kMaxBranch];
                float probs[kMaxVerifyT - 1][kMaxBranch];
                const auto start = Clock::now();
                if (!dflash2_.draft_marginals(draft_depth, ctx, anchor, &tokens[0][0], &probs[0][0], stream, err))
                    return false;
                DForkCands cands[kMaxVerifyT - 1];
                const int depth_limit = std::min(nodes - 1, draft_depth);
                for (int d = 0; d < depth_limit; ++d) {
                    cands[d].n = kMaxBranch;
                    std::copy_n(tokens[d], kMaxBranch, cands[d].toks);
                    std::copy_n(probs[d], kMaxBranch, cands[d].probs);
                }
                builder.params_mut().max_nodes = nodes - 1;
                TreeSpec spec;
                builder.build(anchor, ctx, cands, depth_limit, spec);
                if (spec.n_nodes != nodes) { err = "Tree calibration did not fill the node budget"; return false; }
                const auto before_verify = Clock::now();
                if (!verify_tree_exl3(spec, predictions, err)) return false;
                const auto end = Clock::now();
                if (trial >= 5)
                    std::printf("TREE_CALIB %d %d %.6f %.6f\n", ctx, nodes,
                                ms(end - before_verify), ms(end - start));
            }
        }
        std::fflush(stdout);
    }
    return true;
}


bool UkaEngine::teacher_forced_metrics(const std::vector<int32_t>& prompt_ids,
                                       const std::vector<int32_t>& forced_tokens,
                                       bool tree_mode, int width, int max_rows,
                                       TeacherForcedMetrics& out, std::string& err) {
    if (sampling_.temperature != 0.0f) { err = "teacher-forced metrics require greedy sampling"; return false; }
    if (std::getenv("UKA_NO_FUSED_LMHEAD") == nullptr) {
        err = "teacher-forced metrics require UKA_NO_FUSED_LMHEAD=1 so logits are materialized";
        return false;
    }
    if (!verify_ready_) { err = "verify scratch is not initialized"; return false; }
    if (tree_mode && !ensure_tree_scratch(err)) return false;
    width = std::max(2, std::min(width, kMaxVerifyT));
    const int rows = std::max(1, std::min<int>(max_rows, forced_tokens.size() - 1));
    const int vocab = static_cast<int>(tok_.vocab_size());
    std::vector<float> ref(size_t(rows + 1) * vocab);
    auto copy_logits = [&](const float* dev, float* dst) {
        if (!gpu_status(hipStreamSynchronize(rt_.primary_stream()), err)) return false;
        return hipMemcpy(dst, dev, size_t(vocab) * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess;
    };

    int32_t next = 0;
    reset_state();
    if (!prefill_tokens(prompt_ids, next, err)) return false;
    if (!copy_logits(d_logits_, ref.data())) { err = "failed to copy prefill logits"; return false; }
    for (int i = 0; i < rows; ++i) {
        int32_t pred = 0;
        if (!forward_token(forced_tokens[i], pred, err, true)) return false;
        if (!copy_logits(d_logits_, ref.data() + size_t(i + 1) * vocab)) { err = "failed to copy serial logits"; return false; }
    }

    reset_state();
    if (!prefill_tokens(prompt_ids, next, err)) return false;
    hipStream_t ps = rt_.primary_stream();
    double sum_abs = 0.0;
    size_t count_abs = 0;
    std::vector<float> cand(vocab);
    int compared = 0;
    for (int base = 0; base < rows; base += width) {
        const int T = std::min(width, rows - base);
        if (T <= 0) break;
        std::vector<int32_t> preds;
        if (!tree_mode) {
            std::vector<int32_t> toks(forced_tokens.begin() + base, forced_tokens.begin() + base + T);
            const int32_t ple_prev_snap[2] = {ple_prev_[0], ple_prev_[1]};
            if (!verify_tokens_batch(toks, preds, err)) return false;
            if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
            for (int j = 0; j < T; ++j) {
                const float* r = ref.data() + size_t(base + j + 1) * vocab;
                if (hipMemcpy(cand.data(), v_logits_ + size_t(j) * vocab, size_t(vocab) * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                    err = "failed to copy linear verify logits"; return false;
                }
                if (std::memcmp(r, cand.data(), size_t(vocab) * sizeof(float)) == 0)
                    ++out.bitwise_equal_rows;
                int ra = 0, ca = 0;
                for (int v = 1; v < vocab; ++v) {
                    if (r[v] > r[ra]) ra = v;
                    if (cand[v] > cand[ca]) ca = v;
                }
                if (ra == ca) ++out.top1_agree;
                for (int v = 0; v < vocab; ++v) {
                    if (!std::isfinite(cand[v]) || !std::isfinite(r[v])) {
                        err = "nonfinite teacher-forced logits";
                        return false;
                    }
                    const double d = std::fabs(double(cand[v]) - double(r[v]));
                    out.max_abs = std::max(out.max_abs, d);
                    sum_abs += d;
                }
                count_abs += vocab;
                ++compared;
            }
            if (T < static_cast<int>(toks.size())) {
                if (!rollback_verified_state(cur_pos_, T, ple_prev_snap, toks, ps, err)) return false;
            } else if (parity_pool_) {
                gdn_parity_ ^= 1;
            }
        } else {
            TreeSpec spec{};
            spec.n_nodes = T;
            spec.max_depth = T - 1;
            spec.base_pos = cur_pos_;
            for (int i = 0; i < T; ++i) {
                spec.tokens[i] = forced_tokens[base + i];
                spec.parent[i] = i ? i - 1 : -1;
                spec.depth[i] = i;
                spec.ancestor_mask[i] = (uint32_t(1) << (i + 1)) - 1u;
                spec.position_ids[i] = spec.base_pos + i;
                spec.path_indices[i] = i;
                spec.valid_mask |= uint32_t(1) << i;
                spec.spine_mask |= uint32_t(1) << i;
                for (int tap = 0; tap < 3; ++tap) spec.conv_src[i][tap] = i - (3 - tap);
                spec.conv_src[i][3] = i;
            }
            spec.leaf_mask = uint32_t(1) << (T - 1);
            if (!tree_spec_validate(spec)) { err = "internal chain TreeSpec validation failed"; return false; }
            if (!verify_tree_exl3(spec, preds, err)) return false;
            if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
            for (int j = 0; j < T; ++j) {
                const float* r = ref.data() + size_t(base + j + 1) * vocab;
                if (hipMemcpy(cand.data(), v_logits_ + size_t(j) * vocab, size_t(vocab) * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                    err = "failed to copy tree verify logits"; return false;
                }
                if (std::memcmp(r, cand.data(), size_t(vocab) * sizeof(float)) == 0)
                    ++out.bitwise_equal_rows;
                int ra = 0, ca = 0;
                for (int v = 1; v < vocab; ++v) {
                    if (r[v] > r[ra]) ra = v;
                    if (cand[v] > cand[ca]) ca = v;
                }
                if (ra == ca) ++out.top1_agree;
                for (int v = 0; v < vocab; ++v) {
                    if (!std::isfinite(cand[v]) || !std::isfinite(r[v])) {
                        err = "nonfinite teacher-forced logits";
                        return false;
                    }
                    const double d = std::fabs(double(cand[v]) - double(r[v]));
                    out.max_abs = std::max(out.max_abs, d);
                    sum_abs += d;
                }
                count_abs += vocab;
                ++compared;
            }
            if (!commit_tree_state(spec, T, spec.base_pos, ps, err)) return false;
        }
    }
    out.rows = compared;
    out.mean_abs = count_abs ? sum_abs / double(count_abs) : 0.0;
    return true;
}

bool UkaEngine::speculative_step_tree(int32_t cur_tok, std::vector<int32_t>& out_tokens,
                                      int& out_n_draft, int& out_n_acc, std::string& err) {
    out_tokens.clear();
    out_n_draft = 0;
    out_n_acc = 0;
    const int pos0  = cur_pos_;
    const int avail = max_seq_ - cur_pos_;
    if (!gpu_status(hipSetDevice(rt_.primary().id), err)) return false;
    hipStream_t ps = rt_.primary_stream();

    const bool prof = prof_enabled();
    const bool tree_diag = tree_diag_enabled();
    const auto diag_start = std::chrono::steady_clock::now();
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t0 = prof ? now_ms() : 0.0;

    const bool decode_order = !mix_ && use_gguf_decode_order() && !expert_aware_ &&
        !std::getenv("UKA_GGUF_PARALLEL_TREE");
    if (!decode_order && !ensure_tree_scratch(err)) return false;

    if (abc_active() && !abc_rebuild_context(pos0, ps, err)) return false;
    const int draft_pos = abc_active() ? abc_draft_base_pos(pos0) : pos0;
    const int cap = abc_active() ? photon_cap_ : 0;
    const auto evict_nodes = tree_evict_nodes(tree_evict_set_);
    int draft_nodes = tree_nodes_;
    if (tree_evict_) {
        const auto end = std::upper_bound(evict_nodes.begin(), evict_nodes.end(), avail);
        draft_nodes = end == evict_nodes.begin() ? 1 : *(end - 1);
    }
    if (cap) draft_nodes = std::min(draft_nodes, cap);
    const int limit = std::min({draft_nodes - 1, dflash2_.max_draft_tokens(), avail - 1});
    if (avail < 2 || (tree_evict_ && limit < 1)) {
        int32_t next = 0;
        if (!forward_token(cur_tok, next, err)) return false;
        out_tokens.push_back(next);
        return true;
    }

    const bool sequoia_on = sequoia_tree_requested();
    const bool selector = !sequoia_on && dfork_.params().selector_gamma > 0.0;
    const float* selector_edges = nullptr;
    // 1. One DFlash2 block-diffusion forward -> per-position TRUE marginals.
    int32_t cand_toks[kMaxVerifyT - 1][kMaxBranch];
    float   cand_probs[kMaxVerifyT - 1][kMaxBranch];
    // The root is always verified. Run it while the drafter reads the prior
    // context, and publish the root tap only after that read completes.
    const bool overlap_requested = decode_order && !tree_evict_ && !prof && d_dflash_cap_ &&
        !std::getenv("UKA_TARGETROWS");
    if (overlap_requested && !tree_draft_stream_) {
        hipStreamCreateWithFlags(&tree_draft_stream_, hipStreamNonBlocking);
    }
    const bool overlap_root = overlap_requested && tree_draft_stream_;
    const bool ngram_on = ngram_branch_enabled_ && limit > 0;
    std::future<NgramBranchLookup> ngram_future;
    auto launch_ngram_lookup = [&] {
        if (!ngram_on || ngram_future.valid()) return;
        const int32_t order = ngram_branch_params_.min_match;
        if (cached_tokens_.size() + 1 < static_cast<size_t>(order)) return;
        if (ngram_branch_params_.v2) {
            std::vector<int32_t> context;
            context.reserve(cached_tokens_.size() + 1);
            context.insert(context.end(), cached_tokens_.begin(), cached_tokens_.end());
            context.push_back(cur_tok);
            ngram_future = std::async(std::launch::async, [this, context = std::move(context)] {
                return ngram_branch_.lookup_chain(context.data(), context.size());
            });
            return;
        }
        std::array<int32_t, NgramBranchIndex::kMaxOrder> context{};
        const size_t base = cached_tokens_.size() - static_cast<size_t>(order - 1);
        for (int32_t i = 0; i < order - 1; ++i) context[i] = cached_tokens_[base + i];
        context[order - 1] = cur_tok;
        const int32_t max_nodes = ngram_branch_params_.max_nodes;
        ngram_future = std::async(std::launch::async, [this, context, order, max_nodes] {
            return ngram_branch_.lookup(context.data(), static_cast<size_t>(order), max_nodes);
        });
    };
    int32_t root_prediction = 0;
    if (overlap_root) {
        if (!gpu_status(hipEventRecord(ev_primary_, ps), err) ||
            !gpu_status(hipStreamWaitEvent(tree_draft_stream_, ev_primary_, 0), err)) return false;
        if (!dflash2_.begin_draft_marginals(limit, draft_pos, cur_tok, tree_draft_stream_, err)) return false;
        launch_ngram_lookup();
        const bool root_ok = forward_token_impl(cur_tok, root_prediction, err, false, false);
        std::string draft_err;
        const bool draft_ok = dflash2_.finish_draft_marginals(
            limit, &cand_toks[0][0], &cand_probs[0][0], draft_err, selector ? &selector_edges : nullptr);
        if (!root_ok) return false;
        if (!draft_ok) { err = std::move(draft_err); return false; }
        if (abc_active()) {
            if (!abc_capture_rows(d_dflash_cap_, 1, pos0, ps, err)) return false;
        } else if (!dflash2_.commit_context(d_dflash_cap_, 1, pos0, ps, err)) return false;
    } else if (limit > 0) {
        if (ngram_on) {
            if (!dflash2_.begin_draft_marginals(limit, draft_pos, cur_tok, ps, err)) return false;
            launch_ngram_lookup();
            if (!dflash2_.finish_draft_marginals(limit, &cand_toks[0][0], &cand_probs[0][0], err,
                                                 selector ? &selector_edges : nullptr)) return false;
        } else if (!dflash2_.draft_marginals(limit, draft_pos, cur_tok, &cand_toks[0][0],
                                             &cand_probs[0][0], ps, err,
                                             selector ? &selector_edges : nullptr)) {
            return false;
        }
    }
    double t1 = prof ? now_ms() : 0.0;

    // 2. DForkTree build (beam expand + global top-B ancestor-closed select).
    DForkCands cands[kMaxVerifyT - 1];
    for (int k = 0; k < limit; ++k) {
        cands[k].n = kMaxBranch;
        std::memcpy(cands[k].toks,  cand_toks[k],  kMaxBranch * sizeof(int32_t));
        std::memcpy(cands[k].probs, cand_probs[k], kMaxBranch * sizeof(float));
        if (selector)
            cands[k].selector_edges = selector_edges + k * kMaxBranch * kMaxBranch;
    }
    // Expert-aware: predict each candidate's expert footprint (token -> last
    // observed set; unseen tokens get the conservative global union) and seed
    // the root union with experts already touched recently.
    ExpertSet ea_sets[kMaxVerifyT - 1][kMaxBranch];
    if (expert_aware_) {
        ExpertSet& base = dfork_.expert_base_union();
        base = expert_tracker_.recent_union();
        base.or_inplace(expert_step_union_);
        for (int k = 0; k < limit; ++k) {
            for (int j = 0; j < kMaxBranch; ++j) {
                const auto it = tok_experts_.find(cands[k].toks[j]);
                ea_sets[k][j] = it != tok_experts_.end() ? it->second : expert_global_;
            }
            cands[k].experts = ea_sets[k];
        }
    }
    // UKA_TARGETROWS=1: rerank the depth-1 (first-branch) candidates with the
    // retained target row for this exact root address (committed context +
    // anchor). No exact-address row -> candidates untouched (bit-identical).
    const bool tr_on = (std::getenv("UKA_TARGETROWS") != nullptr);
    const bool uni_on = (std::getenv("UKA_UNISPEC") != nullptr);
    if (tr_on && limit > 0) {
        const int32_t tn = static_cast<int32_t>(
            std::min<size_t>(cached_tokens_.size(), kTargetCtxTail));
        target_rows_.rerank_depth1(cached_tokens_.data() + cached_tokens_.size() - tn,
                                   tn, cur_tok, cands[0].toks, cands[0].probs, cands[0].n);
    }
    NgramBranchLookup ngram_lookup;
    if (ngram_branch_enabled_ && ngram_future.valid()) ngram_lookup = ngram_future.get();
    const bool ngram_v2_active = ngram_branch_enabled_ && ngram_branch_params_.v2;
    const NgramBranchLookup* evict_ngram_lookup = ngram_v2_active ? &ngram_lookup : nullptr;
    const NgramBranchParams* evict_ngram_params = ngram_v2_active ? &ngram_branch_params_ : nullptr;
    TreeSpec ngram_baseline_spec;
    NgramBranchInjectionStats ngram_stats;
    bool ngram_injected = false;

    TreeSpec spec;
    SequoiaTreeBuilder sequoia;
    int selected_nodes = 0;
    double selected_expected = 0.0;
    double selected_cost = 0.0;
    const int saved_budget = dfork_.params().max_nodes;
    if (cap) dfork_.params_mut().max_nodes = std::min(saved_budget, cap - 1);
    if (tree_evict_) {
        const auto choice = tree_evict_select(cur_tok, pos0, draft_nodes, cands, dfork_,
                                              sequoia_on, tree_evict_set_, selector, limit,
                                              evict_ngram_lookup, evict_ngram_params);
        spec = choice.spec;
        selected_nodes = choice.nodes;
        selected_expected = choice.expected;
        selected_cost = choice.cost;
        tree_last_nodes_ = choice.nodes;
        ngram_injected = choice.ngram_injected;
        ngram_stats = choice.ngram_stats;
        ngram_baseline_spec = choice.pre_ngram_spec;
    } else if (sequoia_on) {
        sequoia.params_mut().max_nodes = dfork_.params().max_nodes;
        sequoia.build(cur_tok, pos0, cands, limit, spec);
    } else {
        dfork_.build(cur_tok, pos0, cands, limit, spec);
    }
    if (cap) dfork_.params_mut().max_nodes = saved_budget;
    if (!tree_evict_) selected_nodes = spec.n_nodes;

    TreeSpec oracle;
    double oracle_expected = 0.0;
    if (tree_diag) {
        const int oracle_nodes = std::max(1, std::min(8, draft_nodes));
        auto& params = dfork_.params_mut();
        const int original_budget = params.max_nodes;
        params.max_nodes = oracle_nodes - 1;
        const int oracle_depth = std::min(oracle_nodes - 1, limit);
        double oracle_reach = 0.0;
        if (sequoia_on) {
            SequoiaTreeBuilder oracle_sequoia;
            oracle_sequoia.params_mut().max_nodes = params.max_nodes;
            oracle_sequoia.build(cur_tok, pos0, cands, oracle_depth, oracle, &oracle_reach);
        } else if (selector) {
            dfork_.build(cur_tok, pos0, cands, oracle_depth, oracle, &oracle_reach);
        } else {
            dfork_.build(cur_tok, pos0, cands, oracle_depth, oracle);
        }
        params.max_nodes = original_budget;
        if (sequoia_on || selector) {
            oracle_expected = 1.0 + oracle_reach;
        } else {
            double reach[kMaxTreeNodes] = {1.0};
            oracle_expected = 1.0;
            for (int node = 1; node < oracle.n_nodes; ++node) {
                const auto& row = cands[oracle.depth[node] - 1];
                for (int j = 0; j < row.n; ++j) {
                    if (row.toks[j] == oracle.tokens[node]) {
                        reach[node] = reach[oracle.parent[node]] * row.probs[j];
                        break;
                    }
                }
                oracle_expected += reach[node];
            }
        }
    }

    int eval_count = 0;
    int32_t eval_nodes[8] = {};
    double eval_expected[8] = {};
    double eval_cost[8] = {};
    double eval_score[8] = {};
    if (tree_diag && tree_evict_) {
        for (int nodes : tree_evict_nodes(tree_evict_set_)) {
            if (nodes > draft_nodes || eval_count >= 8) break;
            const auto evaluated = tree_evict_candidate_choice(cur_tok, pos0, nodes, cands, dfork_,
                                                               sequoia_on, tree_evict_set_, selector, limit,
                                                               evict_ngram_lookup, evict_ngram_params);
            eval_nodes[eval_count] = nodes;
            eval_expected[eval_count] = evaluated.expected;
            eval_cost[eval_count] = evaluated.cost;
            eval_score[eval_count] = evaluated.score;
            ++eval_count;
        }
    }

    if (ngram_branch_enabled_ && (!tree_evict_ || !ngram_v2_active)) {
        float first_conf = 0.0f;
        if (limit > 0) {
            for (int32_t j = 0; j < kMaxBranch; ++j)
                first_conf = std::max(first_conf, cand_probs[0][j]);
        }
        if (ngram_v2_active) ngram_baseline_spec = spec;
        ngram_injected = ngram_branch_inject(spec, ngram_lookup, first_conf,
                                             ngram_branch_params_, &ngram_stats);
    }

    if (cap && spec.n_nodes > cap) {
        err = "PHOTON tree budget exceeded";
        return false;
    }
    const bool ngram_diag = ngram_v2_active &&
        env_flag_default_on(std::getenv("UKA_NGRAM_DIAG"));
    const bool ngram_fired = ngram_v2_active &&
        ngram_branch_v2_triggered(ngram_lookup, ngram_branch_params_);
    if (ngram_diag) {
        ++ngram_diag_total_steps_;
        if (ngram_fired) ++ngram_diag_fired_steps_;
        ngram_diag_injected_nodes_ += static_cast<uint64_t>(std::max(0, ngram_stats.injected));
    }
    auto emit_ngram_diag = [&](int32_t exclusive_accepted) {
        if (!ngram_diag) return;
        ngram_diag_exclusive_accepted_ += static_cast<uint64_t>(std::max(0, exclusive_accepted));
        std::fprintf(stderr,
                     "NGRAM_DIAG {\"step\":%llu,\"fired\":%s,\"mode\":%d,\"match_len\":%d,"
                     "\"injected\":%d,\"chain_nodes\":%d,\"exclusive_accepted\":%d,"
                     "\"ngram_total_steps\":%llu,\"ngram_fired_steps\":%llu,"
                     "\"ngram_injected_nodes\":%llu,\"ngram_exclusive_accepted\":%llu}\n",
                     static_cast<unsigned long long>(ngram_diag_total_steps_),
                     ngram_fired ? "true" : "false", ngram_stats.mode, ngram_lookup.match_len,
                     ngram_stats.injected, ngram_stats.chain_nodes, exclusive_accepted,
                     static_cast<unsigned long long>(ngram_diag_total_steps_),
                     static_cast<unsigned long long>(ngram_diag_fired_steps_),
                     static_cast<unsigned long long>(ngram_diag_injected_nodes_),
                     static_cast<unsigned long long>(ngram_diag_exclusive_accepted_));
    };

    if (tree_evict_ && selected_nodes == 1 && spec.n_nodes == 1) {
        int32_t next = 0;
        if (!forward_token(cur_tok, next, err, true)) return false;
        out_tokens.push_back(next);
        if (prof) {
            if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
            std::fprintf(stderr, "\n[uka-tree-prof fallback nodes=1 acc=0/0] draft=%.2fms | verify=%.2f | commit=0.00\n",
                         t1 - t0, now_ms() - t1);
        }
        dfork_.pmi().add_tokens(&cur_tok, 1);
        if (uni_on) {
            unispec_.note_committed(&cur_tok, 1);
            unispec_.note_round(0, 0);
        }
        if (expert_aware_) expert_step_union_.clear();
        tr_pending_row_.n = 0;
        if (tree_diag) {
            if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
            const int32_t fallback_path = 0;
            const int32_t fallback_pred = next;
            TreeDiagEvent event;
            event.round = ++tree_diag_round_;
            event.pos0 = pos0;
            event.draft_k = limit;
            event.selected_nodes = selected_nodes;
            event.accepted_drafts = 0;
            event.n_keep = 1;
            event.fallback = true;
            event.step_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - diag_start).count();
            event.selected_expected = selected_expected;
            event.selected_cost = selected_cost;
            event.oracle_expected = oracle_expected;
            event.eval_count = eval_count;
            std::memcpy(event.eval_nodes, eval_nodes, sizeof(eval_nodes));
            std::memcpy(event.eval_expected, eval_expected, sizeof(eval_expected));
            std::memcpy(event.eval_cost, eval_cost, sizeof(eval_cost));
            std::memcpy(event.eval_score, eval_score, sizeof(eval_score));
            event.spec = &spec;
            event.oracle = &oracle;
            event.path = &fallback_path;
            event.path_preds = &fallback_pred;
            event.cands = cands;
            emit_tree_diag(event);
        }
        emit_ngram_diag(0);
        return true;
    }

    // The GGUF correctness path evaluates only the reachable greedy branch.
    // Decode advances the canonical state as each node is checked. In the
    // batched path every node has a prediction before the accepted path commits.
    std::vector<int32_t> preds;
    if (!decode_order && !verify_tree_exl3(spec, preds, err)) return false;

    // Descend to the child whose token matches the target's prediction.
    int32_t path[kMaxTreeNodes];
    int32_t path_toks[kMaxTreeNodes];
    int32_t path_preds[kMaxTreeNodes] = {};
    int n_keep = 0;
    int node = 0;
    path[n_keep++] = 0;
    int32_t prediction = 0;
    for (;;) {
        if (decode_order) {
            if (overlap_root && node == 0) {
                prediction = root_prediction;
            } else if (!forward_token(spec.tokens[node], prediction, err)) {
                return false;
            }
        } else {
            prediction = preds[node];
        }
        path_preds[n_keep - 1] = prediction;
        int next = -1;
        for (int c = 1; c < spec.n_nodes; ++c)
            if (spec.parent[c] == node && spec.tokens[c] == prediction) { next = c; break; }
        if (next < 0) break;
        path[n_keep++] = next;
        node = next;
    }
    int32_t ngram_exclusive_step = 0;
    if (ngram_diag && ngram_injected && ngram_baseline_spec.n_nodes > 0) {
        const int32_t baseline_keep = ngram_branch_baseline_accepted(
            ngram_baseline_spec, path_preds, n_keep);
        ngram_exclusive_step = std::max(0, n_keep - baseline_keep);
    }
    double t2 = 0.0;
    if (prof) {
        if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
        t2 = now_ms();
    }
    for (int r = 0; r < n_keep; ++r) path_toks[r] = spec.tokens[path[r]];
    if (!decode_order) {
        std::memcpy(spec.path_indices, path, size_t(n_keep) * sizeof(int32_t));
        if (!commit_tree_state(spec, n_keep, pos0, ps, err)) return false;
    }
    // Off-spine accounting: once the greedy walk descends to any child that
    // is not the first-listed child of its parent, every later accepted token
    // lives on a branch a first-child chain could never have proposed.
    {
        bool off = false;
        for (int r = 1; r < n_keep; ++r) {
            int fc = -1;
            for (int c = 1; c < spec.n_nodes; ++c)
                if (spec.parent[c] == path[r - 1]) { fc = c; break; }
            if (path[r] != fc) off = true;
            if (off) ++tree_offspine_acc_;
        }
    }
    for (int r = 1; r < n_keep; ++r) out_tokens.push_back(path_toks[r]);
    out_tokens.push_back(prediction); // bonus token at the terminal node

    if (!decode_order) {
        const size_t hist_base = cached_tokens_.size();
        cached_tokens_.insert(cached_tokens_.end(), path_toks, path_toks + n_keep);
        hist_note_appended(hist_base, n_keep);
        if (suffix_drafter_) suffix_drafter_->append_tokens(path_toks, n_keep);
        note_ngram_tokens(path_toks, n_keep);
    }
    dfork_.pmi().add_tokens(path_toks, n_keep);
    if (uni_on) {
        unispec_.note_committed(path_toks, n_keep);
        unispec_.note_round(n_keep - 1, spec.n_nodes - 1);
    }
    // UKA_TARGETROWS: retain the target top-K row captured at the next root
    // address (committed context + bonus). tr_pending_row_ is filled by the
    // top-K capture path; until one produces a row this stays a no-op and the
    // depth-1 rerank above never fires.
    if (tr_on && tr_pending_row_.n > 0) {
        const int32_t tn = static_cast<int32_t>(
            std::min<size_t>(cached_tokens_.size(), kTargetCtxTail));
        target_rows_.record(cached_tokens_.data() + cached_tokens_.size() - tn, tn,
                            out_tokens.back(), tr_pending_row_.toks,
                            tr_pending_row_.probs, tr_pending_row_.n);
    }
    tr_pending_row_.n = 0; // consumed or stale: never carried across rounds
    // Feed the accepted nodes' observed footprints (rows = tree node indices)
    // back into the routing tracker + token predictor.
    if (expert_aware_) expert_note_accepted_idx(path, path_toks, n_keep);

    if (!decode_order) {
        // 6. Gather the accepted path's captured hidden states (path order) and
        //    feed the DFlash2 context ring.
        for (int r = 0; r < n_keep; ++r) vs_path_[r] = path[r];
        const auto path_dev = reinterpret_cast<const int32_t*>(
            static_cast<uint8_t*>(vs_d0_) + (reinterpret_cast<uintptr_t>(vs_path_) -
                                             reinterpret_cast<uintptr_t>(v_shared_.host_ptr)));
        kernels::launch_dflash2_gather(v_dflash_cap_, path_dev, n_keep,
                                       spec_tap_width(ModelGeometry(model_.config()).hidden()),
                                       v_tree_gather_, ps);
        if (abc_active()) {
            if (!abc_capture_rows(v_tree_gather_, n_keep, pos0, ps, err)) return false;
        } else if (!dflash2_.commit_context(v_tree_gather_, n_keep, pos0, ps, err)) return false;
        if (d_dflash_cap_) {
            const size_t row_elems = size_t(spec_tap_width(ModelGeometry(model_.config()).hidden()));
            if (!gpu_status(hipMemcpyAsync(d_dflash_cap_, v_tree_gather_ + size_t(n_keep - 1) * row_elems,
                           row_elems * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;
        }
    }

    if (prof) {
        if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
        const double t3 = now_ms();
        static int ts_step_cnt = 0;
        if (++ts_step_cnt <= 8) {
            std::fprintf(stderr, "\n[uka-tree-prof step=%d nodes=%d acc=%d/%d] draft=%.2fms | verify=%.2f | commit=%.2f\n",
                         ts_step_cnt, spec.n_nodes, n_keep - 1, spec.n_nodes - 1, t1 - t0, t2 - t1, t3 - t2);
            std::fflush(stderr);
        }
    }

    if (tree_diag) {
        if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
        TreeDiagEvent event;
        event.round = ++tree_diag_round_;
        event.pos0 = pos0;
        event.draft_k = limit;
        event.selected_nodes = selected_nodes;
        event.accepted_drafts = n_keep - 1;
        event.n_keep = n_keep;
        event.fallback = false;
        event.step_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - diag_start).count();
        event.selected_expected = selected_expected;
        event.selected_cost = selected_cost;
        event.oracle_expected = oracle_expected;
        event.eval_count = eval_count;
        std::memcpy(event.eval_nodes, eval_nodes, sizeof(eval_nodes));
        std::memcpy(event.eval_expected, eval_expected, sizeof(eval_expected));
        std::memcpy(event.eval_cost, eval_cost, sizeof(eval_cost));
        std::memcpy(event.eval_score, eval_score, sizeof(eval_score));
        event.spec = &spec;
        event.oracle = &oracle;
        event.path = path;
        event.path_preds = path_preds;
        event.cands = cands;
        emit_tree_diag(event);
    }

    emit_ngram_diag(ngram_exclusive_step);
    out_n_draft = spec.n_nodes - 1;
    out_n_acc   = n_keep - 1;
    return true;
}

} // namespace uka
