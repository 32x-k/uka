#include "engine_internal.hpp"
#include "uka/env_flags.hpp"
#include "uka/dfly2_draft.hpp"
#include "uka/kernels.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/quant.hpp"
#include "uka/tree_evict_lut.hpp"
#include "uka/tree_evict_select.hpp"
#include "uka/zh_filter_tables.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <new>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace uka {

using namespace engine_detail;

namespace {
std::vector<uint32_t> build_cjk64k_draft_vocab(const BpeTokenizer& tok, size_t target = 65536);
} // namespace

bool UkaEngine::load_mtp(const std::string& mtp_gguf_path, int n_draft, std::string& err) {
    mtp_n_draft_ = std::max(1, std::min(kMaxVerifyT - 1, n_draft));
    if (mix_) {
        // MIX1 has no NextN tail of its own: bind an external GGUF NextN
        // block to the exact MIX1 token table and LM head (shared, not copied).
        const int H = static_cast<int>(model_.config().embedding_length);
        const int V = static_cast<int>(tok_.vocab_size());
        MtpDrafter::TargetHooks hooks;
        hooks.embed = [this](const int32_t* ids, float* out, int T, hipStream_t s) {
            embed_mix(ids, 0, out, T, s, 1);
        };
        hooks.lm_head = [this, H, V](const float* x, float* logits, hipStream_t s) {
            project(w_output_, x, logits, V, H, s);
        };
        mtp_.set_target_hooks(std::move(hooks));
    }
    if (!mtp_.load(mtp_gguf_path, model_.config(), max_seq_,
                   w_token_embd_.ptr, w_token_embd_.type, w_output_.type, w_output_.ptr,
                   static_cast<int>(tok_.vocab_size()), rt_.primary().id, err,
                   rt_.primary_stream())) {
        return false;
    }
    if (mix_ && !env_flag_default_off(std::getenv("UKA_MTP_FULL_VOCAB"))) {
        // The full 248K-row head dominates each draft step; draft over a
        // 128K-row cjk subset (verify still scores the full vocabulary). The
        // 64K DFlash2 subset drops too many code-heavy ASCII tokens.
        std::string gerr;
        if (!mtp_.gather_draft_head(build_cjk64k_draft_vocab(tok_, 131072), gerr))
            std::fprintf(stderr, "[uka-mtp] Warning: gathered draft head unavailable (%s); using the full head\n",
                         gerr.c_str());
    }
    if (d_ban_mask_) mtp_.set_ban_mask(d_ban_mask_, ban_penalty_, rt_.primary_stream());
    // MIX1 verify of T rows is ~2x (T=2) to ~3.4x (T=5) a plain step, so a
    // fixed depth loses whenever acceptance drops; gate each round on the
    // drafts' softmax confidence (see MtpConfidenceGate). GGUF keeps the
    // fixed-depth path unless UKA_MTP_ADAPTIVE=1. UKA_MTP_ADAPTIVE=0 forces
    // fixed depth everywhere; UKA_MTP_CONF_THRESHOLD overrides the gate.
    const char* adaptive_env = std::getenv("UKA_MTP_ADAPTIVE");
    mtp_adaptive_ = adaptive_env ? env_flag_default_off(adaptive_env) : static_cast<bool>(mix_);
    double threshold = MtpConfidenceGate::kDefaultThreshold;
    if (const char* t = std::getenv("UKA_MTP_CONF_THRESHOLD")) {
        char* end = nullptr;
        const double v = std::strtod(t, &end);
        if (end != t && v >= 0.0 && v <= 1.0) threshold = v;
    }
    mtp_policy_.configure(mtp_n_draft_, threshold);
    mtp_.enable_draft_prob(mtp_adaptive_, rt_.primary_stream());
    if (!init_verify_scratch(mtp_n_draft_ + 1, err)) return false;
    // The gate verifies any chain length 1..mtp_n_draft_; graph every width so
    // shortened rounds do not fall back to eager launches.
    if (!require_valid_state(err)) return false;
    if (mtp_adaptive_) {
        for (int T = 2; T <= mtp_n_draft_; ++T) build_verify_graphs(T);
    }
    return true;
}

namespace {

// Decode valid UTF-8 string into Unicode code points (returns false on invalid UTF-8 / partial byte tokens)
bool utf8_to_codepoints(const std::string& s, std::vector<uint32_t>& out) {
    out.clear();
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const uint8_t c = static_cast<uint8_t>(s[i]);
        if (c < 0x80u) {
            out.push_back(c);
            ++i;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < n) {
            const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            if ((c1 & 0xC0u) != 0x80u) return false;
            out.push_back(((c & 0x1Fu) << 6) | (c1 & 0x3Fu));
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < n) {
            const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
            out.push_back(((c & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu));
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < n) {
            const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
            const uint8_t c3 = static_cast<uint8_t>(s[i + 3]);
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) return false;
            out.push_back(((c & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu));
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

// cjk64k gathered draft vocabulary (`kTarget` sorted token IDs, 65,536 for
// DFlash2): control tokens, Kana/JP punctuation, JIS X 0213 kanji, then
// ASCII/English/code in BPE-ID order. Shared by
// the DFlash2 and MTP draft heads; drafts outside it are simply never proposed.
std::vector<uint32_t> build_cjk64k_draft_vocab(const BpeTokenizer& tok, size_t kTarget) {
    const uint32_t V = tok.vocab_size();
    std::vector<uint8_t> selected(V, 0);
    std::vector<uint32_t> ids;
    ids.reserve(kTarget);
    auto add_id = [&](uint32_t id) {
        if (id < V && !selected[id] && ids.size() < kTarget) {
            selected[id] = 1;
            ids.push_back(id);
        }
    };

    // 1. All special/control tokens (including <think>, </think>, <|im_end|>, etc.)
    for (uint32_t id = 248000u; id < V; ++id) add_id(id);

    // 2. All pure ASCII / English / code + Hiragana / Katakana / CJK punctuation / JIS X 0213 kanji
    std::vector<uint32_t> cps;
    std::vector<uint32_t> ascii_ids, kana_ids, jis_kanji_ids;
    for (uint32_t id = 0; id < 248000u; ++id) {
        const std::string s = tok.decode(static_cast<int32_t>(id));
        if (s.empty()) continue;
        if (!utf8_to_codepoints(s, cps)) {
            if (id < 256u) ascii_ids.push_back(id);
            continue;
        }
        bool all_ascii = true, has_kana_or_jp_punct = false, has_cjk = false, all_jis_cjk = true;
        for (uint32_t cp : cps) {
            if (cp >= 0x80u) all_ascii = false;
            if ((cp >= 0x3000u && cp <= 0x30FFu) || (cp >= 0xFF00u && cp <= 0xFFEFu)) has_kana_or_jp_punct = true;
            if (is_cjk_ideograph(cp)) {
                has_cjk = true;
                if (!is_jis_cjk(cp, true)) all_jis_cjk = false;
            }
        }
        if (all_ascii) ascii_ids.push_back(id);
        else if (has_kana_or_jp_punct && (!has_cjk || all_jis_cjk)) kana_ids.push_back(id);
        else if (has_cjk && all_jis_cjk) jis_kanji_ids.push_back(id);
    }
    // Priority: Kana/JP-punct (~5.5K) -> JIS X 0213 Kanji (~25K) -> top ASCII/English/Code (~35K)
    for (uint32_t id : kana_ids) add_id(id);
    for (uint32_t id : jis_kanji_ids) add_id(id);
    for (uint32_t id : ascii_ids) add_id(id);
    for (uint32_t id = 0; id < V && ids.size() < kTarget; ++id) add_id(id);
    std::sort(ids.begin(), ids.end());
    return ids;
}

} // namespace

bool UkaEngine::configure_zh_filter(bool hard_ban, bool use_jis2013, std::string& err) {
    const uint32_t V = tok_.vocab_size();
    if (V == 0) { err = "Tokenizer not loaded"; return false; }

    // Curated Chinese-only function words / discourse particles (zero overlap with normal Japanese!)
    static const std::unordered_set<std::string> kZhOnlyWords = {
        "可以", "一个", "的一", "了一", "是一", "没有", "就是", "不是", "什么", "如果",
        "但是", "所以", "怎么", "为什么", "这里", "那里", "我们", "你们", "他们", "它们",
        "因为", "或者", "而且", "已经", "还是", "这个", "那个", "这些", "那些", "这样",
        "那样", "只有", "只要", "虽然", "不过", "然后", "接着", "比如", "例如", "以及",
        "关于", "对于", "应该", "必须", "不能", "不会", "不用", "吗", "呢", "吧", "啊",
        "呀", "哦", "嗯", "呗", "啦", "这", "那", "哪", "谁", "怎", "啥", "咱", "您",
        "并且", "因此", "从而", "于是", "既然", "即使", "尽管", "无论", "不管", "除非",
        "除了", "另外", "此外", "同时", "首先", "其次", "最后", "总之", "的话", "一下",
        "一些", "一种", "一般", "一直", "一定", "一起", "一边", "一共", "知道", "觉得",
        "认为", "希望", "想要", "需要", "东西", "时候", "地方", "问题", "办法", "意思"
    };

    std::vector<uint8_t> h_mask(V, 0);
    std::vector<uint32_t> cps;
    int n_non_jis = 0, n_zh_word = 0;

    for (uint32_t id = 0; id < V; ++id) {
        if (id >= 248000u) continue; // Never ban Qwen special/control tokens!
        const std::string s = tok_.decode(static_cast<int32_t>(id));
        if (s.empty()) continue;
        if (kZhOnlyWords.count(s)) {
            h_mask[id] = 1;
            ++n_zh_word;
            continue;
        }
        if (!utf8_to_codepoints(s, cps)) continue;
        for (uint32_t cp : cps) {
            if (is_cjk_ideograph(cp) && !is_jis_cjk(cp, use_jis2013)) {
                h_mask[id] = 1;
                ++n_non_jis;
                break;
            }
        }
    }

    hipSetDevice(rt_.primary().id);
    if (!d_ban_mask_) {
        if (!alloc_vram(d_ban_mask_, V, vram_allocs_, err)) return false;
    }
    if (auto st = hipMemcpy(d_ban_mask_, h_mask.data(), V, hipMemcpyHostToDevice); st != hipSuccess) {
        err = std::string("Chinese token mask upload failed: ") + hipGetErrorString(st);
        return false;
    }
    h_ban_mask_ = std::move(h_mask);
    ban_penalty_ = hard_ban ? -1e30f : -8.0f;

    // Rebuild LM Head HIP Graph & any active Verify / MTP graphs with the new ban mask!
    rebuild_lm_graphs();
    if (mtp_.is_loaded()) mtp_.set_ban_mask(d_ban_mask_, ban_penalty_, rt_.primary_stream());
    if (!require_valid_state(err)) return false;
    if (dflash2_.is_loaded()) dflash2_.set_ban_mask(d_ban_mask_, ban_penalty_);

    std::fprintf(stderr, "[uka] Chinese token filter ON (%s, %s, penalty=%s): %d non-JIS + %d zh-words = %d/%u tokens\n",
                 hard_ban ? "HARD" : "SOFT",
                 use_jis2013 ? "JIS X 0213" : "JIS X 0208",
                 hard_ban ? "-inf" : "-8.0",
                 n_non_jis, n_zh_word, n_non_jis + n_zh_word, V);
    return true;
}

bool UkaEngine::load_dflash2(const std::string& dflash2_dir, int n_draft, std::string& err, bool use_cjk64k) {
    dflash2_n_draft_ = std::max(1, std::min(15, n_draft));
    dflash2_burst_streak_ = 0;
    if (!dflash2_.load(dflash2_dir,
                       w_token_embd_.ptr, w_token_embd_.type, w_output_.type, w_output_.ptr,
                       static_cast<int>(tok_.vocab_size()), rt_.primary().id, err,
                       ModelGeometry(model_.config()).hidden())) {
        return false;
    }
    dflash2_n_draft_ = std::min(dflash2_n_draft_, dflash2_.max_draft_tokens());
    if (!mix_ && !exl3_ && w_token_embd_.type != TensorType::Q8_0 && w_token_embd_.type != TensorType::Q5_K) {
        err = "DFlash2 GGUF embedding supports Q8_0 or Q5_K token_embd.weight";
        return false;
    }
    if (const char* dir = std::getenv("UKA_PREFIX_DISK_DIR"); dir && *dir) {
        ckpt_dflash_file_ = dflash2_dir.ends_with(".safetensors") ? dflash2_dir :
            (std::filesystem::path(dflash2_dir) / "model.safetensors").string();
    }
    if (d_ban_mask_) dflash2_.set_ban_mask(d_ban_mask_, ban_penalty_);
    if (exl3_) {
        // Rebind the drafter's embedding gather + shared LM head to the EXL3
        // BF16 table and Trellis matrix.
        if (!dflash2_.bind_exl3_main(static_cast<const uint16_t*>(w_token_embd_.ptr), w_output_.matrix, err)) {
            return false;
        }
    }
    // Canonical single-token hidden-tap buffer. Prefill/verify copy the last
    // committed row here as well, making it persistent DFlash2 state rather
    // than per-path scratch; checkpoints snapshot and restore it.
    if (!d_dflash_cap_ && !alloc_vram(d_dflash_cap_, size_t(spec_tap_width(ModelGeometry(model_.config()).hidden())), vram_allocs_, err)) {
        return false;
    }

    // Build cjk64k gathered draft vocabulary (65,536 rows: ASCII/English/code + Kana + JIS X 0213 + control tokens)!
    // (EXL3 uses the full-vocab Trellis head — a gathered vocab would misalign the selector.)
    if (use_cjk64k && !exl3_ && w_output_.type == TensorType::UKA_Q8) {
        std::vector<uint32_t> ids = build_cjk64k_draft_vocab(tok_);
        std::string gerr;
        if (!dflash2_.configure_vocab_gather(ids, rt_.primary_stream(), gerr)) {
            std::fprintf(stderr, "[uka-dflash2] Warning: cjk64k vocab gather fallback to full vocab (%s)\n", gerr.c_str());
        }
    }

    if (!init_verify_scratch(dflash2_n_draft_ + 1, err)) return false;
    if (!abc_configure_from_env(err)) return false;
    // Pre-build HIP graphs for adaptive verify sizes T in {2, 3, 4, 6, 8, 12, 16} (supports Burst-15!)
    for (int t : {2, 3, 4, 6, 8, 12, 16}) {
        if (t <= dflash2_n_draft_ + 1 && !v_graphs_[t].ready) build_verify_graphs(t);
    }

    // Optional DForkTree speculative decoding: UKA_TREE_SPEC=1 or explicit
    // UKA_TREE_EVICT=1 enables it; UKA_TREE_NODES sets the node budget (default 8).
    const bool tree_spec_env = std::getenv("UKA_TREE_SPEC") != nullptr;
    const bool evict_auto_env = std::getenv("UKA_TREE_EVICT") != nullptr &&
                                tree_evict_requested();
    if (tree_spec_env || evict_auto_env) {
        const char* tn = std::getenv("UKA_TREE_NODES");
        std::string terr;
        if (!set_tree_spec(tn ? std::atoi(tn) : 8, terr)) {
            if (evict_auto_env) { err = terr; return false; }
            std::fprintf(stderr, "[uka] tree-spec disabled: %s\n", terr.c_str());
        }
    }
    return true;
}

bool UkaEngine::enable_suffix_draft(std::string& err) {
    if (suffix_drafter_) return true;
    if (!init_verify_scratch(kSuffixDraftLimit + 1, err)) return false;
    suffix_drafter_ = std::make_unique<SuffixDrafter>();
    suffix_drafter_->append_tokens(cached_tokens_.data(), cached_tokens_.size());
    // The fused-verify predicate depends on suffix_drafter_ — recapture any
    // graphs baked while it was still null.
    rebuild_lm_graphs();
    return true;
}

bool UkaEngine::speculative_step(int32_t cur_tok, std::vector<int32_t>& out_tokens, int& out_n_draft, int& out_n_acc, std::string& err) {
    if (!require_valid_state(err)) return false;
    out_tokens.clear();
    out_n_draft = 0;
    out_n_acc = 0;
    auto decode_one = [&]() {
        int32_t next = 0;
        if (!forward_token(cur_tok, next, err)) return false;
        out_tokens.push_back(next);
        return true;
    };
    const int avail = max_seq_ - cur_pos_;
    if (!sampling_.legacy_greedy() || !has_speculator() || !verify_ready_ || avail <= 1) return decode_one();

    // DForkTree speculative path (DFlash2, greedy fused-argmax only). EXL3 uses
    // Trellis expert/LM kernels; GGUF uses the quantized dense/grouped-MoE path.
    if (tree_spec_ && dflash2_.is_loaded() && !use_host_sampling()) {
        return speculative_step_tree(cur_tok, out_tokens, out_n_draft, out_n_acc, err);
    }

    // DFly2 host-reference drafter (--dfly2): block-parallel student over the
    // paired QSA12 KV/Index Share. Only when no GPU drafter is loaded — the
    // D2H staging makes this the correctness path, not the fast path.
    if (dfly2_ckpt_.loaded && !dflash2_.is_loaded() && !mtp_.is_loaded()) {
        return speculative_step_dfly2(cur_tok, out_tokens, out_n_draft, out_n_acc, err);
    }

    const int pos0 = cur_pos_;
    const int hc_dim = ModelGeometry(model_.config()).hc_width();

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();

    const bool prof = prof_enabled();
    const bool abc_prof = std::getenv("UKA_ABC_PROF") != nullptr;
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    if (abc_prof) {
        hipStreamSynchronize(ps);
        if (gdn_commit_stream_) hipStreamSynchronize(gdn_commit_stream_);
    }
    double t0 = (prof || abc_prof) ? now_ms() : 0.0;
    double abc_ms_rebuild = 0.0, abc_ms_draft = 0.0, abc_ms_verify = 0.0,
           abc_ms_rollback = 0.0, abc_ms_commit = 0.0;

    if (dflash2_.is_loaded() || (suffix_drafter_ && !mtp_.is_loaded())) {
        // BanditSpec online (drafter, draft_len) controller (UKA_BANDIT_SPEC=0
        // restores the fixed heuristic policy below).
        const char* bandit_env = std::getenv("UKA_BANDIT_SPEC");
        const bool bandit_on = !bandit_env || bandit_env[0] != '0';
        const bool uni_on = (std::getenv("UKA_UNISPEC") != nullptr);

        DraftResult proposal;
        if (suffix_drafter_) {
            // cur_tok is the pending target prediction, just beyond the cached prefix.
            std::array<int32_t, 32> recent;
            const size_t n = std::min(cached_tokens_.size(), recent.size() - 1);
            std::copy_n(cached_tokens_.end() - n, n, recent.begin());
            recent[n] = cur_tok;
            proposal = suffix_drafter_->speculate(recent.data(), n + 1, std::min(kSuffixDraftLimit, avail - 1));
        }

        BanditSpecController::Arm barm{BanditSpecController::Drafter::None, 0};
        const double bt0 = bandit_on ? now_ms() : 0.0;
        if (bandit_on) {
            // The drafter's max_draft_tokens() (block_size - 1, capped at 15)
            // is the hard depth contract; a checkpoint with block_size 8 must
            // not be offered the tabulated len-8 arm.
            barm = bandit_spec_.select(!proposal.tokens.empty(),
                                       static_cast<int>(proposal.tokens.size()),
                                       dflash2_.is_loaded(),
                                       dflash2_.max_draft_tokens());
            if (barm.mode == BanditSpecController::Drafter::None) {
                if (!decode_one()) return false;
                bandit_spec_.update(barm, 1, now_ms() - bt0);
                return true;
            }
        }

        std::vector<int32_t> drafts;
        std::vector<float> confs;
        if (bandit_on) {
            if (barm.mode == BanditSpecController::Drafter::Suffix) {
                // select() only offers Suffix arms that fit the observed match.
                const int k = std::min<int>(barm.draft_len, proposal.tokens.size());
                drafts.assign(proposal.tokens.begin(), proposal.tokens.begin() + k);
            }
        } else if (suffix_drafter_ &&
                   (!dflash2_.is_loaded() || (proposal.expected_accept >= 1.5f && proposal.match_len >= 4))) {
            drafts = std::move(proposal.tokens);
        }

        // --draft-temp (stochastic draft): only when the target itself samples
        // (--temp > 0). Resolved Td < 0 -> target temperature; Td == 0 -> the
        // deterministic argmax walk (identical to the legacy draft stream).
        // The realized per-position proposal q' feeds exact min(1, p/q')
        // verification below. Suffix drafts stay deterministic (q = 1).
        bool drafts_stochastic = false;
        double  q_probs[15][16];
        int32_t q_toks[15][16];
        if (drafts.empty()) {
            if (!dflash2_.is_loaded()) return decode_one(); // under bandit, select() only yields feasible arms
            const int limit = std::max(1, std::min(bandit_on ? std::min(barm.draft_len, dflash2_.max_draft_tokens())
                                                            : dflash2_n_draft_, avail - 1));
            const float td = (sampling_.temperature > 0.0f) ? sampling_.draft_temp() : 0.0f;
            drafts_stochastic = (td > 0.0f);
            int draft_base_pos = pos0;
            double abc_t_rebuild0 = 0.0, abc_t_draft0 = abc_prof ? now_ms() : 0.0;
            if (abc_active()) {
                abc_t_rebuild0 = abc_prof ? now_ms() : 0.0;
                if (!abc_rebuild_context(pos0, ps, err)) return false;
                if (abc_prof) {
                    hipStreamSynchronize(ps);
                    abc_ms_rebuild = now_ms() - abc_t_rebuild0;
                    abc_t_draft0 = now_ms();
                }
                draft_base_pos = abc_draft_base_pos(pos0);
            }
            if (!dflash2_.draft_block(limit, draft_base_pos, cur_tok, drafts, confs, ps, err,
                                      td, drafts_stochastic ? &rng_ : nullptr,
                                      drafts_stochastic ? &q_probs[0][0] : nullptr,
                                      drafts_stochastic ? &q_toks[0][0] : nullptr)) return false;
            if (abc_prof) {
                hipStreamSynchronize(ps);
                abc_ms_draft = now_ms() - abc_t_draft0;
            }
        }
        // UKA_UNISPEC=1: estimate per-draft acceptance confidence from the
        // confidence-weighted n-gram scorer. This feeds the verify-length
        // optimizer below — suffix drafts otherwise carry no confidences.
        if (uni_on && !drafts.empty() && confs.empty()) {
            int32_t uctx[33];
            const size_t un = std::min(cached_tokens_.size(), size_t(32));
            std::copy_n(cached_tokens_.end() - un, un, uctx);
            uctx[un] = cur_tok;
            confs.resize(drafts.size());
            unispec_.confidences(uctx, static_cast<int32_t>(un + 1),
                                 drafts.data(), static_cast<int32_t>(drafts.size()),
                                 confs.data());
        }
        double t1 = (prof || abc_prof) ? now_ms() : 0.0;
        const int K_draft = static_cast<int>(drafts.size());
        int K = K_draft;
        if (!confs.empty() && K_draft >= 3) {
            auto verify_cost = [&](int T) -> double {
                if (exl3_) {
                    // R9700 + 8060S, fixed-T DFlash2 verify in milliseconds.
                    static constexpr double costs[] = {0, 0, 35, 37, 41, 49, 52, 54, 57};
                    return T <= 8 ? costs[T] : costs[8] + 4.0 * (T - 8);
                }
                // Calibrated from real DFlash2 + verify timings (T=3 ~42ms, T=4 ~43ms, T=6 ~55ms)
                static constexpr double kCosts[9] = {0.0, 22.0, 34.0, 42.0, 43.0, 49.0, 55.0, 60.0, 65.0};
                return (T <= 8) ? kCosts[T] : (58.0 + 5.5 * double(T - 8));
            };
            double survival = 1.0;
            double exp_toks = 1.0;
            double best_eff = 0.0;
            int best_T = std::min(4, K_draft + 1);
            for (int p = 0; p < K_draft; ++p) {
                const double q = std::clamp(double(confs[p]), 0.01, 0.995);
                survival *= q;
                exp_toks += survival;
                const int T_cand = p + 2;
                // GGUF prefers pre-graphed T in {2, 3, 4, 6, 8} or K_draft + 1; EXL3 has no verify graphs.
                if (exl3_ || v_graphs_[T_cand].ready || T_cand == K_draft + 1) {
                    const double eff = exp_toks / verify_cost(T_cand);
                    if (eff > best_eff) {
                        best_eff = eff;
                        best_T = T_cand;
                    }
                }
            }
            K = best_T - 1;
        }

        std::vector<int32_t> verify_toks;
        verify_toks.reserve(K + 1);
        verify_toks.push_back(cur_tok);
        for (int d = 0; d < K; ++d) verify_toks.push_back(drafts[d]);

        const int32_t ple_prev_snap[2] = {ple_prev_[0], ple_prev_[1]};
        std::vector<int32_t> preds;
        hcp_observe_verify(K + 1, pos0);
        auto hcp_tx = hcp_open_verify(K + 1, pos0);
        const double abc_t_verify0 = abc_prof ? now_ms() : 0.0;
        if (!verify_tokens_batch(verify_toks, preds, err)) return false;
        if (abc_prof) {
            hipStreamSynchronize(ps);
            abc_ms_verify = now_ms() - abc_t_verify0;
        }
        double t2 = (prof || abc_prof) ? now_ms() : 0.0;

        int n_acc = 0;
        const bool update_sampling_history = suffix_drafter_ && use_host_sampling() && sampling_.repetition_penalty > 1.0f;
        if (update_sampling_history) {
            cached_tokens_.push_back(cur_tok);
            hist_note_appended(cached_tokens_.size() - 1, 1);
        }
        // preds has one entry per *verified* row; HybridSpec may have pruned
        // tail candidates at the layer-0 router, so bound the accept walk by
        // preds.size() (identical to K+1 when pruning is off).
        const int vrows = static_cast<int>(preds.size());
        // When the verify lm head ran fused it already applied ban/repeat
        // penalties into preds — skip the per-position sampling loop.
        if (use_host_sampling() && !last_verify_fused_) {
            const int V = static_cast<int>(tok_.vocab_size());
            int32_t bonus_tok = 0;
            bool rejected = false;
            for (int p = 0; p < K && p + 1 < vrows; ++p) {
                bool acc_p = false;
                int32_t tok_p = 0;
                const int32_t* qt = drafts_stochastic ? q_toks[p]  : nullptr;
                const double*  qp = drafts_stochastic ? q_probs[p] : nullptr;
                const int      qn = drafts_stochastic ? 16 : 0;
                sample_verify_step(v_logits_ + size_t(p) * V, V, verify_toks[p + 1],
                                   qt, qp, qn, acc_p, tok_p, ps);
                if (acc_p) {
                    out_tokens.push_back(verify_toks[p + 1]);
                    if (update_sampling_history) {
                        cached_tokens_.push_back(tok_p);
                        hist_note_appended(cached_tokens_.size() - 1, 1);
                    }
                    ++n_acc;
                } else {
                    bonus_tok = tok_p;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus_tok = sample_from_logits(v_logits_ + size_t(std::min(K, vrows - 1)) * V, V, ps);
            }
            out_tokens.push_back(bonus_tok);
        } else {
            while (n_acc < K && n_acc + 1 < vrows && preds[n_acc] == verify_toks[n_acc + 1]) {
                out_tokens.push_back(verify_toks[n_acc + 1]);
                ++n_acc;
            }
            out_tokens.push_back(preds[n_acc]);
        }
        if (hybridspec_) hybridspec_ctl_.observe_accept(n_acc, vrows - 1);
        const int n_keep = n_acc + 1;
        if (hcp_tx) hcp_note_verify(*hcp_tx, n_keep, n_acc);
        if (expert_aware_) expert_note_accepted(verify_toks.data(), n_keep);
        if (!update_sampling_history) {
            const size_t hist_base = cached_tokens_.size();
            cached_tokens_.insert(cached_tokens_.end(), verify_toks.begin(), verify_toks.begin() + n_keep);
            hist_note_appended(hist_base, n_keep);
        }
        if (suffix_drafter_) suffix_drafter_->append_tokens(verify_toks.data(), n_keep);
        note_ngram_tokens(verify_toks.data(), n_keep);
        if (uni_on) {
            unispec_.note_committed(verify_toks.data(), n_keep);
            unispec_.note_round(n_acc, K);
        }

        if (n_keep < static_cast<int>(verify_toks.size())) {
            if (!rollback_verified_state(pos0, n_keep, ple_prev_snap, verify_toks, ps, err)) return false;
        } else if (parity_pool_) {
            // Full accept: the scratch slot already holds the committed state —
            // commit by an O(1) parity flip (0B copied).
            gdn_parity_ ^= 1;
        }
        double t3 = 0.0;
        if (prof || abc_prof) {
            if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
            t3 = now_ms();
            abc_ms_rollback = t3 - t2;
        }

        if (dflash2_.is_loaded()) {
            if (abc_active()) {
                if (!abc_capture_rows(v_dflash_cap_, n_keep, pos0, ps, err)) return false;
            } else if (!dflash2_.commit_context(v_dflash_cap_, n_keep, pos0, ps, err)) {
                return false;
            }
        }
        if (dflash2_.is_loaded() && d_dflash_cap_) {
            const size_t row_elems = size_t(spec_tap_width(ModelGeometry(model_.config()).hidden()));
            if (!gpu_status(hipMemcpyAsync(d_dflash_cap_, v_dflash_cap_ + size_t(n_keep - 1) * row_elems,
                           row_elems * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;
        }
        if (prof || abc_prof) {
            if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
            double t4 = now_ms();
            abc_ms_commit = t4 - t3;
            if (abc_prof) {
                const double total = t4 - t0;
                const double other = total - abc_ms_rebuild - abc_ms_draft - abc_ms_verify -
                                     abc_ms_rollback - abc_ms_commit;
                std::fprintf(stderr, "[uka-abc-prof] pos=%d acc=%d/%d rebuild=%.3f draft=%.3f verify=%.3f rollback_cpu=%.3f commit=%.3f other_cpu=%.3f total=%.3f\n",
                             pos0, n_acc, K, abc_ms_rebuild, abc_ms_draft, abc_ms_verify,
                             abc_ms_rollback, abc_ms_commit, other, total);
                std::fflush(stderr);
            }
            if (prof) {
                static int df_step_cnt = 0;
                if (++df_step_cnt <= 8) {
                    std::fprintf(stderr, "\n[uka-%s-prof step=%d acc=%d/%d] total=%.2fms | draft=%.2f | verify=%.2f | rollback=%.2f | commit=%.2f\n",
                                 confs.empty() ? "suffix" : "dflash2", df_step_cnt, n_acc, K, t4 - t0, t1 - t0, t2 - t1, t3 - t2, t4 - t3);
                    std::fflush(stderr);
                }
            }
        }
        if (bandit_on) {
            // Sync so the async rollback/commit tail is priced into the reward.
            // The selected arm is reported (not the realized K): per-step
            // confidence trimming is part of the arm's policy.
            if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
            if (gdn_commit_stream_ && !gpu_status(hipStreamSynchronize(gdn_commit_stream_), err)) return false;
            bandit_spec_.update(barm, n_acc + 1, now_ms() - bt0);
        }
        out_n_draft = K;
        out_n_acc = n_acc;
        return true;
    }

    // ---- MTP Speculative Path ----
    const int K_cap = std::min(mtp_n_draft_, avail - 1);
    int K = K_cap;

    // 1. Draft on the R9700-resident MTP drafter. MTP position p consumes
    // (token[p + 1], R[p]); d_R_ is the exact main-model hidden state at pos0 - 1.
    std::vector<int32_t> verify_toks;
    verify_toks.reserve(K_cap + 1);
    verify_toks.push_back(cur_tok);

    int32_t prev_tok = cur_tok;
    const float* R_in = d_R_;
    if (mtp_adaptive_) {
        // The first draft step also writes MTP position pos0 - 1, so a plain
        // round needs no separate MTP sync: the next round's first draft
        // writes pos0.
        int32_t d0 = 0;
        if (!mtp_.step(cur_tok, R_in, pos0 - 1, true, &d0, mtp_R_chain_, ps, err)) return false;
        double cum = mtp_.last_draft_prob();
        if (K_cap < 1 || !mtp_policy_.speculate(cum)) {
            if (!decode_one()) return false;
            mtp_policy_.observe_plain();
            return true;
        }
        verify_toks.push_back(d0);
        prev_tok = d0;
        R_in = mtp_R_chain_;
        for (int d = 1; d < K_cap; ++d) {
            int32_t draft_tok = 0;
            if (!mtp_.step(prev_tok, R_in, pos0 - 1 + d, true, &draft_tok, mtp_R_chain_, ps, err)) return false;
            cum *= mtp_.last_draft_prob();
            if (!mtp_policy_.extend(d, cum)) break;
            verify_toks.push_back(draft_tok);
            prev_tok = draft_tok;
        }
        K = static_cast<int>(verify_toks.size()) - 1;
    } else {
        for (int d = 0; d < K; ++d) {
            int32_t draft_tok = 0;
            if (!mtp_.step(prev_tok, R_in, pos0 - 1 + d, true, &draft_tok, mtp_R_chain_, ps, err)) {
                return false;
            }
            verify_toks.push_back(draft_tok);
            prev_tok = draft_tok;
            R_in = mtp_R_chain_;
        }
    }
    double t1 = prof ? now_ms() : 0.0;

    // 2. Verify all K + 1 tokens in ONE parallel batched pass of the main model!
    const int32_t ple_prev_snap[2] = {ple_prev_[0], ple_prev_[1]};
    std::vector<int32_t> preds;
    hcp_observe_verify(K + 1, pos0);
    auto hcp_tx = hcp_open_verify(K + 1, pos0);
    if (!verify_tokens_batch(verify_toks, preds, err)) return false;
    double t2 = prof ? now_ms() : 0.0;

    // 3. Exact lossless greedy / rejection-sampling acceptance check!
    int n_acc = 0;
    // preds has one entry per *verified* row; HybridSpec may have pruned tail
    // candidates at the layer-0 router (identical to K+1 when pruning is off).
    const int vrows = static_cast<int>(preds.size());
    // A fused verify lm head already applied ban/repeat penalties into preds.
    if (use_host_sampling() && !last_verify_fused_) {
        const int V = static_cast<int>(tok_.vocab_size());
        int32_t bonus_tok = 0;
        bool rejected = false;
        for (int p = 0; p < K && p + 1 < vrows; ++p) {
            bool acc_p = false;
            int32_t tok_p = 0;
            // MTP drafts are produced by an on-GPU argmax: deterministic
            // proposal (q = point mass), so --draft-temp does not apply here.
            sample_verify_step(v_logits_ + size_t(p) * V, V, verify_toks[p + 1],
                               nullptr, nullptr, 0, acc_p, tok_p, ps);
            if (acc_p) {
                out_tokens.push_back(verify_toks[p + 1]);
                ++n_acc;
            } else {
                bonus_tok = tok_p;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            bonus_tok = sample_from_logits(v_logits_ + size_t(std::min(K, vrows - 1)) * V, V, ps);
        }
        out_tokens.push_back(bonus_tok);
    } else {
        while (n_acc < K && n_acc + 1 < vrows && preds[n_acc] == verify_toks[n_acc + 1]) {
            out_tokens.push_back(verify_toks[n_acc + 1]);
            ++n_acc;
        }
        // Always append the bonus token from main model at index n_acc!
        out_tokens.push_back(preds[n_acc]);
    }
    if (hybridspec_) hybridspec_ctl_.observe_accept(n_acc, vrows - 1);
    if (mtp_adaptive_) mtp_policy_.observe_spec(K, n_acc);
    const int n_keep = n_acc + 1;
    if (hcp_tx) hcp_note_verify(*hcp_tx, n_keep, n_acc);
    const size_t hist_base = cached_tokens_.size();
    cached_tokens_.insert(cached_tokens_.end(), verify_toks.begin(), verify_toks.begin() + n_keep);
    hist_note_appended(hist_base, n_keep);
    if (suffix_drafter_) suffix_drafter_->append_tokens(verify_toks.data(), n_keep);
    note_ngram_tokens(verify_toks.data(), n_keep);

    // 4. Copy the exact main-model hidden state of the last kept token into d_R_!
    if (!gpu_status(hipMemcpyAsync(d_R_, v_R_out_ + size_t(n_acc) * hc_dim, size_t(hc_dim) * sizeof(float), hipMemcpyDeviceToDevice, ps), err)) return false;

    // 5. Rollback GDN/PLE state if not all drafts were accepted; on a full
    // accept the parity-pool scratch already holds the committed state.
    if (n_keep < static_cast<int>(verify_toks.size())) {
        if (!rollback_verified_state(pos0, n_keep, ple_prev_snap, verify_toks, ps, err)) return false;
    } else if (parity_pool_) {
        gdn_parity_ ^= 1;
    }
    double t3 = 0.0;
    if (prof) {
        if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
        t3 = now_ms();
    }

    // 6. Sync MTP KV cache with true main-model hidden states for accepted drafts 0..n_acc-1
    // (pos0 - 1 was already filled by Draft 0 using true d_R_!)
    for (int j = 0; j < n_acc; ++j) {
        if (!mtp_.step(verify_toks[j + 1], v_R_out_ + size_t(j) * hc_dim, pos0 + j, false, nullptr, nullptr, ps, err)) {
            return false;
        }
    }
    if (prof) {
        if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
        double t4 = now_ms();
        static int step_cnt = 0;
        if (++step_cnt <= 5) {
            std::fprintf(stderr, "\n[uka-mtp-prof step=%d acc=%d/%d] total=%.2fms | draft=%.2f | verify=%.2f | rollback=%.2f | sync=%.2f\n",
                         step_cnt, n_acc, K, t4 - t0, t1 - t0, t2 - t1, t3 - t2, t4 - t3);
            std::fflush(stderr);
        }
    }

    out_n_draft = K;
    out_n_acc = n_acc;
    return true;
}

// ============================================================================
// DFly2 Native Drafter (--dfly2) — host reference path
// ============================================================================

// One speculative round driven by the DFly2 student: the paired QSA layers'
// committed KV + the last decode's indexer tile selection are staged to host
// (KV Share / Index Share), dfly2_draft_forward produces the draft block, and
// the standard target verify/accept/rollback pipeline decides the commit.
// The D2H staging makes this the correctness reference; the zero-copy device
// path lands with the dfly2_qsa_ops.hip kernels.

} // namespace uka
