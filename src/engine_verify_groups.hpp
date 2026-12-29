#pragma once

#include "engine_internal.hpp"
#include "uka/kernels.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"

namespace uka {

namespace engine_detail {
inline void tally_verify_routes(std::span<uint64_t> counts, std::span<const int32_t> ids) {
    for (int32_t id : ids) {
        if (id >= 0 && size_t(id) < counts.size()) ++counts[id];
    }
}
} // namespace engine_detail

// Linear and tree verification use the same router order and split classes.
// Only the primary consumes the hot descriptors. The cold descriptors and
// row flags are shared with the helper through the prefill exchange buffer.
struct UkaEngine::VerifyGroups {
    struct Tables {
        Exl3Expert* experts;
        int32_t *off, *token, *group, *gu, *down, *pair;

        Tables mapped(auto map) const {
            return {map(experts), map(off), map(token), map(group), map(gu), map(down), map(pair)};
        }
    };

    UkaEngine& e;
    const int rows;
    const bool native;
    const Tables hot, cold;
    __half* input;
    float* cold_out;
    int32_t *flags, *counts;
    const engine_detail::ModelGeometry shape{e.model_.config()};
    const int k = shape.experts_per_token();
    const int capacity = rows * k;
    const int workspace = shape.experts() * 32 + 7 * capacity;
    Exl3TreeMoeSplits splits{};
    int max_gu = 0, max_down = 0;

    // Match pick_splits in exl3_ops.hip, including the 4096 / 256 cap
    // for both grouped projections and the explicit overrides.
    // Sharing a trellis decode is valid only if both reduction orders agree.
    void plan() {
        // EXL3 load validates k=10 and dimensions divisible by 128.
        auto pick = [](int blocks, int target, const char* name) {
            if (const char* value = std::getenv(name)) return std::max(1, std::atoi(value));
            return std::clamp((target + blocks - 1) / blocks, 1, 16);
        };
        for (int c = 1; c <= k; ++c) {
            const int gu = pick(shape.expert_hidden() / 128 * c * 2, 640, "UKA_PREP_SPLITS");
            const int down = pick(shape.hidden() / 128 * c, 160, "UKA_DOWN_SPLITS");
            splits.gu[c] = gu;
            splits.down[c] = down;
            max_gu = std::max(max_gu, gu);
            max_down = std::max(max_down, down);
            int rep = 1;
            while (splits.gu[rep] != gu || splits.down[rep] != down) ++rep;
            splits.split_class[c] = rep;
        }
    }

    template<class T>
    T* map(T* p, bool helper = false) const {
        const auto& s = e.pf_scr_;
        const auto off = reinterpret_cast<uintptr_t>(p) - reinterpret_cast<uintptr_t>(s.shared.host_ptr);
        return reinterpret_cast<T*>(static_cast<uint8_t*>(helper ? s.pfs_d1 : s.pfs_d0) + off);
    }

    Tables primary() const {
        const auto& s = e.pf_scr_;
        if (!native || capacity > shape.experts() || rows > s.max_T)
            return hot.mapped([&](auto* p) { return map(p); });
        // Idle prefill buffers hold n_exp descriptors and at least
        // 6 * max_T * k + 1 integers, including the final offset.
        int32_t* p = s.moe_meta + capacity + 1;
        return {s.moe_exp, s.moe_meta, p, p + capacity, p + 2 * capacity,
                p + 3 * capacity, p + 4 * capacity};
    }

    // The helper reads input only after ev_tree_build_. Publish the
    // shared copy with the local conversion, ahead of the router, so
    // Native need not serialize compute with SDMA on every layer.
    void prepare(hipStream_t stream) const {
        kernels::launch_gr_pre_gated_batch_fp16(
            e.vb_xn_, e.vb_gate_hc_, e.vb_mixed_, e.vb_xfp16_, native ? map(input) : nullptr,
            rows, shape.hidden(), shape.hc_streams(), stream);
    }

    bool build(const LayerWeights& lw, const int32_t* ids, hipStream_t ps, std::string& err) const {
        const auto& s = e.pf_scr_;
        const auto stream = native ? ps : e.rt_.primary_xfer_stream();
        const auto h = primary();
        const auto c = cold.mapped([&](auto* p) { return map(p); });
        hipError_t st = hipSuccess;
        if (!native) {
            st = hipEventRecord(e.ev_primary_, ps);
            if (st == hipSuccess) st = hipStreamWaitEvent(stream, e.ev_primary_, 0);
            if (st == hipSuccess)
                st = hipMemcpyAsync(input, e.vb_xfp16_, size_t(rows) * shape.hidden() * sizeof(__half),
                                    hipMemcpyDeviceToHost, stream);
        }
        if (st == hipSuccess) {
            static const bool fused = [] {
                const char* env = std::getenv("UKA_FUSED_GROUP_BUILD");
                return !env || env[0] != '0';
            }();
            if (fused && rows <= kMaxVerifyT && k <= 10)
                st = launch_exl3_tree_moe_group_build_fused(
                    ids, rows, k, shape.experts(), lw.m1_hot_slot, lw.m1_experts, splits, capacity,
                    h.experts, h.off, h.token, h.group, h.gu, h.down, h.pair,
                    c.experts, c.off, c.token, c.group, c.gu, c.down, c.pair,
                    map(flags), s.moe_scratch + workspace, map(counts), stream);
            else
                st = launch_exl3_tree_moe_group_build(
                    ids, rows, k, shape.experts(), lw.m1_hot_slot, lw.m1_experts, splits, capacity,
                    h.experts, h.off, h.token, h.group, h.gu, h.down, h.pair,
                    c.experts, c.off, c.token, c.group, c.gu, c.down, c.pair,
                    map(flags), s.moe_scratch + workspace, map(counts), s.moe_scratch, workspace, stream);
        }
        if (st == hipSuccess) st = hipEventRecord(e.ev_tree_build_, stream);
        return e.gpu_status(st, err);
    }

    hipError_t run(const LayerWeights& lw, bool helper, hipStream_t stream) const {
        const auto table = helper ? cold.mapped([&](auto* p) { return map(p, true); }) : primary();
        const auto* count = helper ? map(counts, true) : e.pf_scr_.moe_scratch + workspace;
        const auto* groups = count + (helper ? kExl3TreeMoeColdGroups : kExl3TreeMoeHotGroups);
        const auto* pairs = count + (helper ? kExl3TreeMoeColdPairs : kExl3TreeMoeHotPairs);
        const auto* x = reinterpret_cast<const _Float16*>(helper ? map(input, true) : e.vb_xfp16_);
        auto* scratch = reinterpret_cast<_Float16*>(helper ? e.vc_inter_ : e.vb_hot_inter_);
        // The combine reads half rows. Reuse the original output buffers
        // and round once, at the end of the router-ordered reduction.
        auto* out = reinterpret_cast<_Float16*>(helper ? map(cold_out, true) : e.vb_hot_out_);
        const auto off = reinterpret_cast<uintptr_t>(e.vs_rw_) - reinterpret_cast<uintptr_t>(e.v_shared_.host_ptr);
        auto* weights = reinterpret_cast<float*>(static_cast<uint8_t*>(helper ? e.vs_d1_ : e.vs_d0_) + off);
        hipError_t st = hipStreamWaitEvent(stream, e.ev_tree_build_, 0);
        if (st == hipSuccess)
            st = launch_exl3_moe_grouped_gate_up_swiglu(
                table.experts, table.off, table.token, table.group, table.gu, capacity, capacity,
                max_gu, shape.expert_hidden(), x, scratch, stream, rows, e.exl3_low_rates_only_,
                groups, pairs, lw.exl3_gate_up_rate_x2, e.exl3_mixed_format_);
        if (st == hipSuccess)
            st = launch_exl3_moe_grouped_down_weighted(
                table.experts, table.off, table.group, table.down, capacity, capacity, max_down,
                shape.hidden(), scratch, table.pair, weights, rows, k, nullptr, stream, e.exl3_low_rates_only_,
                groups, lw.exl3_down_rate_x2, e.exl3_mixed_format_, out);
        if (st == hipSuccess) st = hipEventRecord(helper ? e.ev_tree_cold_ : e.ev_tree_hot_, stream);
        return st;
    }

    // Both expert queues read the published metadata. Join before the next
    // layer recycles the exchange buffer or overwrites any router outputs.
    bool combine(const LayerWeights& lw, hipStream_t ps, std::string& err) const {
        if (lw.m1_has_cold) {
            if (!e.gpu_status(hipSetDevice(e.rt_.helper().id), err)) return false;
            const auto st = run(lw, true, e.rt_.helper_stream());
            const auto restore = hipSetDevice(e.rt_.primary().id);
            if (!e.gpu_status(st, err) || !e.gpu_status(restore, err)) return false;
        }
        hipError_t st = run(lw, false, e.rt_.primary_xfer_stream());
        if (st == hipSuccess) st = hipStreamWaitEvent(ps, e.ev_tree_hot_, 0);
        if (st == hipSuccess && lw.m1_has_cold) st = hipStreamWaitEvent(ps, e.ev_tree_cold_, 0);
        if (!e.gpu_status(st, err)) return false;
        const int H = shape.hidden();
        const auto* hot16 = reinterpret_cast<const __half*>(e.vb_hot_out_);
        const auto* cold16 = reinterpret_cast<const __half*>(map(cold_out));
        kernels::launch_moe_combine_and_gr_write_batch(e.vb_sh_out_, hot16, cold16, map(flags),
                                                        e.vb_inj_, e.vb_R_, rows, H, shape.hc_streams(), ps);
        return true;
    }
};

} // namespace uka
