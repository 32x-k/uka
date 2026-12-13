#include "engine_internal.hpp"
#include "uka/dflash_abc_plan.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace uka {

namespace {

std::string abc_lower(const char* s) {
    std::string out = s ? s : "";
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

int abc_env_int(const char* name, int fallback) {
    const char* e = std::getenv(name);
    return (e && *e) ? std::atoi(e) : fallback;
}

bool abc_find_marker(const BpeTokenizer& tok, const std::vector<int32_t>& ids,
                     const char* marker, int& out_pos, int& out_end) {
    if (!marker || !*marker) return false;
    const std::vector<int32_t> needle = tok.encode(marker);
    if (needle.empty() || needle.size() > ids.size()) return false;
    auto it = std::search(ids.begin(), ids.end(), needle.begin(), needle.end());
    if (it == ids.end()) return false;
    out_pos = static_cast<int>(it - ids.begin());
    out_end = out_pos + static_cast<int>(needle.size());
    return true;
}

bool abc_spans_overlap(int a0, int a1, int b0, int b1) {
    return a0 < b1 && b0 < a1;
}

} // namespace

bool UkaEngine::abc_configure_from_env(std::string& err) {
    const char* mode_env = std::getenv("UKA_DFLASH_ABC");
    if (!mode_env || !*mode_env) return true;
    const std::string mode = abc_lower(mode_env);
    if (mode == "a") abc_mode_ = DflashAbcMode::A;
    else if (mode == "b_orig") abc_mode_ = DflashAbcMode::BOrig;
    else if (mode == "b_virt") abc_mode_ = DflashAbcMode::BVirt;
    else if (mode == "b_virt_online") abc_mode_ = DflashAbcMode::BOnline;
    else if (mode == "b_orig_online") abc_mode_ = DflashAbcMode::BOnlineOrig;
    else if (mode == "b_virt_hierarchical") abc_mode_ = DflashAbcMode::BHierarchical;
    else if (mode == "c_orig") abc_mode_ = DflashAbcMode::COrig;
    else if (mode == "c_virt") abc_mode_ = DflashAbcMode::CVirt;
    else {
        err = "UKA_DFLASH_ABC must be one of A, B_orig, B_virt, B_virt_online, B_orig_online, B_virt_hierarchical, C_orig, C_virt";
        return false;
    }

    abc_hist_len_ = abc_env_int("UKA_DFLASH_ABC_HIST_LEN", 512);
    abc_local_len_ = abc_env_int("UKA_DFLASH_ABC_LOCAL_LEN", 1536);
    abc_context_len_ = abc_env_int("UKA_DFLASH_ABC_CONTEXT_LEN", 2048);
    auto option = [&](const char* name, int& value, int lo, int hi) {
        const char* s = std::getenv(name);
        if (!s) return true;
        const char* end = s + std::strlen(s);
        auto result = std::from_chars(s, end, value);
        if (result.ec == std::errc{} && result.ptr == end && value >= lo && value <= hi) return true;
        err = std::string("Invalid setting for ") + name;
        return false;
    };
    if (!option("UKA_PHOTON_MAX_TREE_NODES", photon_cap_, 2, kMaxVerifyT) ||
        !option("UKA_PHOTON_GATE_MIN_SCORE", photon_min_score_, 0, INT32_MAX)) return false;
    if (std::getenv("UKA_PHOTON_RET_TOKENS")) {
        if (!option("UKA_PHOTON_RET_TOKENS", abc_hist_len_, 1, abc_context_len_ - 1)) return false;
        abc_local_len_ = abc_context_len_ - abc_hist_len_;
    }
    abc_relevant_config_ = abc_env_int("UKA_DFLASH_ABC_REL_START", -1);
    abc_random_config_ = abc_env_int("UKA_DFLASH_ABC_RAND_START", -1);
    abc_reserve_rows_ = abc_env_int("UKA_DFLASH_ABC_RESERVE_ROWS", 512);
    abc_hidden_cache_enabled_ = abc_env_int("UKA_DFLASH_ABC_HIDDEN_CACHE", 1) != 0;
    abc_kv_cache_enabled_ = abc_hidden_cache_enabled_ && abc_env_int("UKA_DFLASH_ABC_KV_CACHE", 1) != 0;
    abc_refresh_tokens_ = abc_env_int("UKA_DFLASH_ABC_REFRESH_TOKENS", 1);
    if (abc_hist_len_ <= 0 || abc_local_len_ <= 0 ||
        abc_hist_len_ + abc_local_len_ != abc_context_len_) {
        err = "A/B/C experiment requires positive hist/local lengths with hist+local=context";
        return false;
    }
    if (abc_context_len_ != dflash2_.sliding_window()) {
        err = "A/B/C context length must match the DFlash2 ring window (set UKA_DFLASH_RING_WINDOW for experimental lengths)";
        return false;
    }
    if (abc_reserve_rows_ < 256) {
        err = "UKA_DFLASH_ABC_RESERVE_ROWS must be at least 256";
        return false;
    }
    if (abc_refresh_tokens_ < 1) {
        err = "UKA_DFLASH_ABC_REFRESH_TOKENS must be at least 1";
        return false;
    }
    if (abc_is_online()) {
        abc_word_pieces_.resize(tok_.vocab_size());
        for (size_t id = 0; id < abc_word_pieces_.size(); ++id) {
            abc_word_pieces_[id] = DflashOnlineRetrieval::word_piece(tok_.decode(static_cast<int32_t>(id)));
        }
    }
    abc_reset_sequence();
    std::fprintf(stderr, "[uka-abc] mode=%s hist=%d local=%d context=%d hidden_cache=%d kv_cache=%d refresh_tokens=%d (experimental packed DFlash2 ring)\n",
                 mode.c_str(), abc_hist_len_, abc_local_len_, abc_context_len_,
                 abc_hidden_cache_enabled_ ? 1 : 0, abc_kv_cache_enabled_ ? 1 : 0, abc_refresh_tokens_);
    return true;
}

void UkaEngine::abc_reset_sequence() {
    const bool online = abc_is_online();
    abc_relevant_start_ = online ? -1 : abc_relevant_config_;
    abc_random_start_ = online ? -1 : abc_random_config_;
    abc_online_disabled_ = false;
    abc_online_ = {};
    if (abc_mode_ != DflashAbcMode::Off) dflash2_.set_packed_ring_mode(true);
    abc_captured_hi_ = 0;
    abc_projected_hi_ = 0;
    abc_prompt_planned_ = false;
    abc_last_build_pos_ = -1;
    abc_built_hist_start_ = -1;
    abc_rebuild_count_ = 0;
    abc_reuse_count_ = 0;
}

bool UkaEngine::abc_begin_prefill(const std::vector<int32_t>& token_ids, int pos0, std::string& err) {
    if (!abc_active()) return true;
    if (abc_prompt_planned_) return true;
    if (pos0 != 0) {
        err = "A/B/C experiment requires a fresh zero-position prefill";
        return false;
    }

    const int prompt_end = pos0 + static_cast<int>(token_ids.size());
    if (abc_is_online() && prompt_end - abc_context_len_ < abc_hist_len_) {
        abc_online_disabled_ = true;
        dflash2_.set_packed_ring_mode(false);
        return true;
    }
    // All prompt IDs are known here. A first-round miss needs no capture or remap.
    if (abc_is_online() && photon_min_score_) {
        const auto match = abc_online_.select(token_ids, prompt_end, abc_context_len_, abc_hist_len_,
            abc_word_pieces_, abc_mode_ == DflashAbcMode::BHierarchical, photon_min_score_);
        std::fprintf(stderr, "[photon] prefill score=%d start=%d\n", match.score, match.start);
        if (match.start < 0) {
            abc_online_disabled_ = true;
            dflash2_.set_packed_ring_mode(false);
            return true;
        }
    }
    const bool need_hist = abc_mode_ == DflashAbcMode::BOrig || abc_mode_ == DflashAbcMode::BVirt ||
                           abc_mode_ == DflashAbcMode::COrig || abc_mode_ == DflashAbcMode::CVirt;
    const bool explicit_random = (abc_mode_ == DflashAbcMode::COrig || abc_mode_ == DflashAbcMode::CVirt) &&
                                 abc_random_start_ >= 0;
    if (need_hist && !explicit_random && abc_relevant_start_ < 0) {
        int mark_pos = 0, mark_end = 0;
        if (abc_find_marker(tok_, token_ids, std::getenv("UKA_DFLASH_ABC_REL_MARK"), mark_pos, mark_end)) {
            abc_relevant_start_ = mark_end;
            std::fprintf(stderr, "[uka-abc] relevant marker tokens [%d,%d), span start=%d\n",
                         mark_pos, mark_end, abc_relevant_start_);
        }
    }
    if (need_hist && !explicit_random && abc_relevant_start_ < 0) {
        err = "B/C modes require UKA_DFLASH_ABC_REL_START or UKA_DFLASH_ABC_REL_MARK";
        return false;
    }

    if (need_hist && abc_random_start_ < 0) {
        int mark_pos = 0, mark_end = 0;
        if (abc_find_marker(tok_, token_ids, std::getenv("UKA_DFLASH_ABC_RAND_MARK"), mark_pos, mark_end)) {
            abc_random_start_ = mark_end;
        } else {
            const int rel0 = abc_relevant_start_;
            const int rel1 = rel0 + abc_hist_len_;
            const int candidates[] = {
                prompt_end / 4,
                prompt_end / 2,
                0,
                std::max(0, prompt_end - abc_context_len_ - abc_hist_len_)
            };
            for (int cand : candidates) {
                cand = std::max(0, std::min(cand, std::max(0, prompt_end - abc_hist_len_)));
                if (!abc_spans_overlap(cand, cand + abc_hist_len_, rel0, rel1)) {
                    abc_random_start_ = cand;
                    break;
                }
            }
        }
    }

    const int target_hidden = engine_detail::ModelGeometry(model_.config()).hidden();
    abc_row_elems_ = spec_tap_width(target_hidden);
    const int capacity = prompt_end + std::min(max_seq_ - prompt_end, abc_reserve_rows_);
    if (capacity < prompt_end) {
        err = "A/B/C capture capacity is smaller than the prompt";
        return false;
    }
    hipSetDevice(rt_.primary().id);
    // Reset can reuse the repositories. Grow before assigning a new KV pitch.
    if (capacity > abc_capacity_rows_) {
        for (float** ptr : {&abc_repo_, &abc_hidden_repo_, &abc_kv_repo_}) {
            if (!*ptr) continue;
            if (hipFree(*ptr) != hipSuccess) {
                err = "A/B/C could not release the previous capture repository";
                return false;
            }
            vram_allocs_.erase(std::find(vram_allocs_.begin(), vram_allocs_.end(), *ptr));
            *ptr = nullptr;
        }
        abc_capacity_rows_ = capacity;
    }
    const size_t rows = static_cast<size_t>(abc_capacity_rows_) * abc_row_elems_;
    if (!abc_hidden_cache_enabled_ && !abc_repo_ && !engine_detail::alloc_vram(abc_repo_, rows, vram_allocs_, err)) return false;
    if (abc_hidden_cache_enabled_ && !abc_hidden_repo_ &&
        !engine_detail::alloc_vram(abc_hidden_repo_, static_cast<size_t>(abc_capacity_rows_) * target_hidden,
                                   vram_allocs_, err)) return false;
    if (abc_kv_cache_enabled_ && !abc_kv_repo_ &&
        !engine_detail::alloc_vram(abc_kv_repo_,
                                   static_cast<size_t>(abc_capacity_rows_) * dflash2_.num_layers() * 2 * dflash2_.kv_width(),
                                   vram_allocs_, err)) return false;
    abc_prompt_planned_ = true;
    abc_captured_hi_ = pos0;
    abc_projected_hi_ = pos0;
    std::fprintf(stderr, "[uka-abc] capture repo: rows=%d x %d floats (%.1f MiB), hidden-cache=%.1f MiB, kv-cache=%.1f MiB, prompt=%d, rel=%d, rand=%d\n",
                 abc_capacity_rows_, abc_row_elems_, abc_repo_ ? rows * sizeof(float) / (1024.0 * 1024.0) : 0.0,
                 abc_hidden_repo_ ? static_cast<size_t>(abc_capacity_rows_) * target_hidden * sizeof(float) / (1024.0 * 1024.0) : 0.0,
                 abc_kv_repo_ ? static_cast<size_t>(abc_capacity_rows_) * dflash2_.num_layers() * 2 * dflash2_.kv_width() * sizeof(float) / (1024.0 * 1024.0) : 0.0,
                 prompt_end, abc_relevant_start_, abc_random_start_);
    return true;
}

bool UkaEngine::abc_capture_rows(const float* captured_dev, int rows, int start_pos,
                                 hipStream_t ps, std::string& err) {
    if (!abc_active() || rows <= 0) return true;
    if (!abc_prompt_planned_ || (abc_hidden_cache_enabled_ ? !abc_hidden_repo_ : !abc_repo_)) {
        err = "A/B/C capture requested before prefill planning";
        return false;
    }
    if (start_pos != abc_captured_hi_) {
        err = "A/B/C capture positions are not contiguous (got start " + std::to_string(start_pos) +
              ", expected " + std::to_string(abc_captured_hi_) + ")";
        return false;
    }
    if (start_pos + rows > abc_capacity_rows_) {
        if (abc_is_online()) {
            return abc_online_fallback(start_pos, ps, err) &&
                   dflash2_.commit_context(captured_dev, rows, start_pos, ps, err);
        }
        err = "A/B/C capture repository overflow";
        return false;
    }
    if (abc_hidden_cache_enabled_) {
        if (!abc_hidden_repo_ || start_pos != abc_projected_hi_) {
            err = "A/B/C hidden-cache projection positions are not contiguous";
            return false;
        }
        float* hidden_dst = abc_hidden_repo_ + static_cast<size_t>(start_pos) * (abc_row_elems_ / spec_tap_count());
        if (!dflash2_.project_context_hidden(captured_dev, rows, hidden_dst, ps, err)) return false;
        if (abc_kv_cache_enabled_) {
            if (!abc_kv_repo_ || !dflash2_.project_context_kv(hidden_dst, rows, start_pos, abc_capacity_rows_,
                                                             abc_kv_repo_, ps, err)) return false;
        }
        abc_projected_hi_ = start_pos + rows;
    } else {
        float* dst = abc_repo_ + static_cast<size_t>(start_pos) * abc_row_elems_;
        const size_t bytes = static_cast<size_t>(rows) * abc_row_elems_ * sizeof(float);
        if (hipMemcpyAsync(dst, captured_dev, bytes, hipMemcpyDeviceToDevice, ps) != hipSuccess) {
            err = "A/B/C hidden-tap repository copy failed";
            return false;
        }
    }
    abc_captured_hi_ = start_pos + rows;
    return true;
}

bool UkaEngine::abc_rebuild_context(int pos0, hipStream_t ps, std::string& err) {
    if (!abc_active()) return true;
    if (!abc_prompt_planned_ || (abc_hidden_cache_enabled_ ? !abc_hidden_repo_ : !abc_repo_)) {
        err = "A/B/C context repository is not initialized";
        return false;
    }
    if (abc_captured_hi_ < pos0) {
        err = "A/B/C missing committed hidden taps before draft position";
        return false;
    }

    if (abc_is_online()) {
        const bool profile = std::getenv("UKA_ABC_PROF") != nullptr;
        const auto started = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const auto match = abc_online_.select(cached_tokens_, pos0, abc_context_len_, abc_hist_len_, abc_word_pieces_,
                                              abc_mode_ == DflashAbcMode::BHierarchical, photon_min_score_);
        if (profile) {
            const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - started;
            std::fprintf(stderr, "[uka-online] pos=%d start=%d score=%d search_ms=%.6f\n",
                         pos0, match.start, match.score, elapsed.count());
        }
        if (match.start < 0) return abc_online_fallback(pos0, ps, err);
        abc_relevant_start_ = match.start;
    }

    DflashAbcPlanMode plan_mode = DflashAbcPlanMode::A;
    if (abc_mode_ == DflashAbcMode::BOrig || abc_mode_ == DflashAbcMode::BOnlineOrig) plan_mode = DflashAbcPlanMode::BOrig;
    else if (abc_mode_ == DflashAbcMode::BVirt || abc_mode_ == DflashAbcMode::BOnline ||
             abc_mode_ == DflashAbcMode::BHierarchical) plan_mode = DflashAbcPlanMode::BVirt;
    else if (abc_mode_ == DflashAbcMode::COrig) plan_mode = DflashAbcPlanMode::COrig;
    else if (abc_mode_ == DflashAbcMode::CVirt) plan_mode = DflashAbcPlanMode::CVirt;
    DflashAbcPlan plan;
    if (!dflash_abc_make_plan(plan_mode, pos0, abc_hist_len_, abc_local_len_, abc_context_len_,
                              abc_relevant_start_, abc_random_start_, plan, err)) {
        err = "A/B/C " + err;
        return false;
    }

    const int historical_start = plan.nspans == 2 ? plan.spans[0].source_start : -1;
    if (abc_last_build_pos_ >= 0 && historical_start == abc_built_hist_start_ &&
        pos0 - abc_last_build_pos_ < abc_refresh_tokens_) {
        ++abc_reuse_count_;
        return true;
    }

    for (int i = 0; i < plan.nspans; ++i) {
        const auto& sp = plan.spans[i];
        if (plan.nspans == 2 && i == 0 && historical_start == abc_built_hist_start_ &&
            (abc_kv_cache_enabled_ || abc_hidden_cache_enabled_)) continue;
        if (!abc_write_span(sp.source_start, sp.rows, sp.write_start, sp.rope_start, ps, err)) return false;
    }
    abc_built_hist_start_ = historical_start;
    abc_last_build_pos_ = pos0;
    ++abc_rebuild_count_;
    return true;
}

bool UkaEngine::abc_write_span(int source, int rows, int write, int rope,
                              hipStream_t ps, std::string& err) {
    if (source + rows > abc_captured_hi_ ||
        (abc_hidden_cache_enabled_ && source + rows > abc_projected_hi_)) {
        err = "A/B/C selected span is outside the committed cache";
        return false;
    }
    if (abc_kv_cache_enabled_) {
        return dflash2_.commit_context_remapped_cached_kv(abc_kv_repo_, source, rows,
                                                          abc_capacity_rows_, write, rope, ps, err);
    }
    if (abc_hidden_cache_enabled_) {
        const int hidden_width = abc_row_elems_ / spec_tap_count();
        const float* src = abc_hidden_repo_ + static_cast<size_t>(source) * hidden_width;
        return dflash2_.commit_context_remapped_hidden(src, rows, write, rope, ps, err);
    }
    const float* src = abc_repo_ + static_cast<size_t>(source) * abc_row_elems_;
    return dflash2_.commit_context_remapped(src, rows, write, rope, ps, err);
}

bool UkaEngine::abc_online_fallback(int pos, hipStream_t ps, std::string& err) {
    const int start = std::max(0, pos - abc_context_len_);
    if (!abc_write_span(start, pos - start, start, start, ps, err)) return false;
    dflash2_.set_committed_hi(pos);
    dflash2_.set_packed_ring_mode(false);
    abc_online_disabled_ = true;
    abc_online_ = {};
    std::fprintf(stderr, "[uka-online] stock fallback pos=%d\n", pos);
    return true;
}

int UkaEngine::abc_draft_base_pos(int pos0) const {
    if (abc_active() && (abc_mode_ == DflashAbcMode::BVirt || abc_mode_ == DflashAbcMode::CVirt ||
                         abc_mode_ == DflashAbcMode::BOnline || abc_mode_ == DflashAbcMode::BHierarchical)) return abc_context_len_;
    return pos0;
}

} // namespace uka
