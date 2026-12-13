#pragma once

#include <string>

namespace uka {

enum class DflashAbcPlanMode { A, BOrig, BVirt, COrig, CVirt };

struct DflashAbcPlanSpan {
    int source_start = 0;
    int rows = 0;
    int write_start = 0;
    int rope_start = 0;
};

struct DflashAbcPlan {
    int nspans = 0;
    DflashAbcPlanSpan spans[2];
    int draft_base_pos = 0;
    bool virtual_rope = false;
};

inline bool dflash_abc_make_plan(DflashAbcPlanMode mode, int pos0,
                                 int hist_len, int local_len, int context_len,
                                 int relevant_start, int random_start,
                                 DflashAbcPlan& out, std::string& err) {
    if (pos0 < context_len) {
        err = "draft position is before a full packed context is available";
        return false;
    }
    if (hist_len <= 0 || local_len <= 0 || context_len <= 0 ||
        hist_len + local_len != context_len) {
        err = "invalid A/B/C context partition";
        return false;
    }

    const bool virt = mode == DflashAbcPlanMode::BVirt || mode == DflashAbcPlanMode::CVirt;
    out.nspans = 0;
    out.virtual_rope = virt;
    out.draft_base_pos = virt ? context_len : pos0;

    auto append = [&](int source_start, int rows) {
        DflashAbcPlanSpan sp;
        sp.source_start = source_start;
        sp.rows = rows;
        sp.write_start = out.nspans == 0 ? 0 : out.spans[out.nspans - 1].write_start + out.spans[out.nspans - 1].rows;
        sp.rope_start = virt ? sp.write_start : source_start;
        out.spans[out.nspans++] = sp;
    };

    if (mode == DflashAbcPlanMode::A) {
        append(pos0 - context_len, context_len);
    } else {
        const bool relevant = mode == DflashAbcPlanMode::BOrig || mode == DflashAbcPlanMode::BVirt;
        const int hist_start = relevant ? relevant_start : random_start;
        append(hist_start, hist_len);
        append(pos0 - local_len, local_len);
    }

    int write_pos = 0;
    for (int i = 0; i < out.nspans; ++i) {
        const DflashAbcPlanSpan& sp = out.spans[i];
        if (sp.source_start < 0 || sp.rows <= 0 || sp.source_start + sp.rows > pos0) {
            err = "selected span is outside the committed context";
            return false;
        }
        if (sp.write_start != write_pos) {
            err = "packed write positions are not contiguous";
            return false;
        }
        write_pos += sp.rows;
        if (virt && sp.rope_start != sp.write_start) {
            err = "virtual RoPE positions are not contiguous packed positions";
            return false;
        }
    }
    if (write_pos != context_len) {
        err = "packed context length mismatch";
        return false;
    }
    if (out.nspans == 2) {
        const DflashAbcPlanSpan& hist = out.spans[0];
        const DflashAbcPlanSpan& local = out.spans[1];
        if (hist.source_start + hist.rows > pos0 - context_len) {
            err = "historical span is not strictly beyond the packed local horizon";
            return false;
        }
        if (hist.source_start + hist.rows > local.source_start) {
            err = "historical and local source spans overlap";
            return false;
        }
        if (virt) {
            if (hist.rope_start != 0 || hist.rope_start + hist.rows != local.rope_start ||
                local.rope_start + local.rows != context_len) {
                err = "virtual RoPE layout is not hist[0,R) + local[R,R+L)";
                return false;
            }
            if (out.draft_base_pos != context_len) {
                err = "virtual draft base does not follow the packed context";
                return false;
            }
        }
    }
    return true;
}

} // namespace uka
