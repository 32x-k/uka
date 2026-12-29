#include "engine_mix.hpp"
#include "engine_internal.hpp"
#include "uka/mix_ref_decode.hpp"
#include "uka/suffix_tree.hpp"
#include "uka/mix_tile_repack.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/prefill_branch.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

asm(".pushsection .rodata\n"
    ".balign 4096\n"
    "uka_mix_code_object:\n"
    ".incbin " "\"" UKA_MIX_HSACO "\"\n"
    ".popsection\n");
extern const char uka_mix_code_object[];

namespace uka::mix {

Runtime::~Runtime() {
    if (module_) hipModuleUnload(module_);
}

// One partial bucket per expert plus the invalid-ID sentinel. Use the
// same bound for allocation and for the grid without a host readback.
static unsigned route_tiles(unsigned pairs, unsigned experts, unsigned width) {
    return std::min(pairs, (pairs + (experts + 1) * (width - 1)) / width);
}

bool Runtime::init(PrefillWmma wmma, unsigned max_cols, unsigned hidden, unsigned ffn, unsigned top_k, unsigned experts,
                   unsigned max_batch, bool bundle, std::vector<void*>& allocations, std::string& err) {
    if (!engine_detail::exl3_status(hipModuleLoadData(&module_, uka_mix_code_object), err)) return false;
    auto load = [&](hipFunction_t& function, const char* name) {
        auto status = hipModuleGetFunction(&function, module_, name);
        if (status == hipSuccess) return true;
        err = std::string(name) + ": " + hipGetErrorString(status);
        return false;
    };
    if (!load(fwht_, "fwht128_wave32") || !load(i8_, "mix_i8_g128_gemv_wave32") ||
        !load(i8_t2_, "mix_i8_g128_gemv_wave32_t2") ||
        !load(i8_tile4_, "mix_i8_tile4") || !load(group_i8_, "mix_prefill_group_i8") ||
        !load(i8_t8_, "mix_i8_g128_gemv_wave32_t8") ||
        !load(i8_m1_, "mix_i8_g128_gemv_wave32_m1u4") ||
        !load(i8_m1_lds_, "mix_i8_g128_gemv_wave32_m1u4_lds") ||
        !load(i8_m1_r2_, wmma.int8 ? "mix_i8_g128_gemv_wave32_m1r2u4_dense" : "mix_i8_g128_gemv_wave32_m1r2u4") ||
        !load(i8_m1_multi_, wmma.int8 ? "mix_i8_g128_gemv_wave32_m1multi_dense" : "mix_i8_g128_gemv_wave32_m1multi") ||
        !load(embed_, "mix_embed") || !load(routed_, "mix_routed_project") ||
        !load(g4_, "mix_i8_g4") || !load(g4_multi_, "mix_i8_g4_multi") ||
        !load(head_pack_, "mix_head_pack") || !load(head_start_, "mix_head_start") ||
        !load(head_score_, "mix_head_score") || !load(head_seed_, "mix_head_seed") ||
        !load(head_refine_, "mix_head_refine") ||
        !load(top_pack_, "mix_head_top_pack") || !load(top_start_, "mix_head_top_start") ||
        !load(top_score_, "mix_head_top_score") || !load(top_seed_, "mix_head_top_seed") ||
        !load(top_kth_, "mix_head_kth") ||
        !load(g4_down_, "mix_i8_g4_down") ||
        !load(g4_tile_, "mix_i8_tile4_g4") || !load(swiglu_, "mix_swiglu_fwht") ||
        !load(swiglu_half_, "mix_swiglu_fwht_half") || !load(reduce_, "mix_routed_reduce")) return false;
    for (unsigned bits = 2; bits <= 6; ++bits) {
        const auto name = "mix_mad1_iqr_gemv_wave32_batch_u" + std::to_string(bits);
        if (!load(mad1_[bits - 2], name.c_str())) return false;
    }
    projection_batch_ = max_batch;
    moe_batch_ = max_batch;

    using engine_detail::alloc_vram;
    if (wmma.int8) {
        const size_t elements = size_t(max_cols) * projection_batch_;
        if (!load(i8_quant_, "mix_i8_prefill_quant") || !load(i8_wmma_, "mix_i8_prefill_wmma") ||
            !load(i8_fwht_quant_, "mix_i8_fwht_quant") ||
            !load(i8_pack_, "mix_i8_pack") || !load(i8_packed_wmma_, "mix_i8_prefill_wmma_packed") ||
            !alloc_vram(i8_activation_, elements, allocations, err) ||
            !alloc_vram(i8_activation_scales_, elements / BLOCK_K, allocations, err))
            return false;
        std::fprintf(stderr, "[uka] MIX1 integer WMMA prefill enabled (batch >= 16)\n");
    }
    if (wmma.mix) {
        if (!load(hc_pack_, "mix_hc_pack") || !load(hc_down_, "mix_hc_down") ||
            !load(hc_down_silu_, "mix_hc_down_silu") || !load(hc_up_, "mix_hc_up") ||
            !load(fwht_half_, "fwht128_wave32_half") || !load(group_wmma_, "mix_prefill_group_wmma")) return false;
        if (bundle) moe_batch_ = 4 * max_batch;
        std::fprintf(stderr, "[uka] MIX1 MAD1 FP16 WMMA prefill enabled\n");
    }
    const size_t pairs = size_t(moe_batch_) * top_k;
    const size_t route_bytes = wmma.mix
        ? route_tiles(pairs, experts, WmmaGroup::width) * sizeof(WmmaGroup)
        : pairs * sizeof(RoutedGroup);
    if (!load(group_routes_, wmma.mix ? "mix_prefill_wmma_routes" : "mix_prefill_group_routes") ||
        !load(group_project_, "mix_prefill_group_project") ||
        !alloc_vram(groups_, route_bytes, allocations, err) ||
        !alloc_vram(group_count_, 1, allocations, err)) return false;
    // Gate/up is dead after SwiGLU, before down writes its first pair.
    // Reuse that allocation to bound the four-chunk working set.
    if (!alloc_vram(down_, pairs * std::max(hidden, 2 * ffn), allocations, err)) return false;
    gate_up_ = down_;
    // Dense projections and routed MoE are serialized on the same stream.
    // Keep packs across chunks of a layer until MoE reuses down_.
    const size_t bytes = pairs * std::max(hidden, 2 * ffn) * sizeof(float);
    if (i8_wmma_) pack_slots_ = std::min(packed_codes_.size(), bytes / pack_bytes);
    return alloc_vram(rotate_, std::max(size_t(max_cols) * projection_batch_, pairs * ffn),
                      allocations, err);
}

bool Runtime::check(std::string& err) {
    if (status_ == hipSuccess) return true;
    err = std::string("MIX1 kernel launch: ") + hipGetErrorString(status_);
    return false;
}

void Runtime::rotate(const float* x, float* y, uint64_t groups, hipStream_t stream) {
    launch(fwht_, (groups + 3) / 4, 1, stream, x, y, groups);
}

bool Runtime::index_head(const Projection& head, unsigned vocab, uint64_t available, hipStream_t stream,
                         std::vector<void*>& allocations, std::string& err) {
    const auto& m = head.matrix;
    // Plane offsets are 32-bit dword indices in the kernels.
    constexpr unsigned words_per_row = 2048 * 3 / 32;
    if (head.cols != 2048 || vocab < 512 || vocab > head.rows || !m.g4 || m.bits != 8 || m.rotated ||
        !m.group_scale || vocab > UINT32_MAX / words_per_row || std::getenv("UKA_NO_FUSED_LMHEAD"))
        return true;
    // Do not displace KV, TWX or any of the full weights for this optional
    // index. Check the actual device as well as the original placement plan.
    const size_t words = size_t(vocab) * words_per_row;
    const size_t bytes = (words + vocab) * sizeof(uint32_t) + sizeof(GreedyState);
    size_t free = 0, total = 0;
    if (bytes + (128ull << 20) > available || hipMemGetInfo(&free, &total) != hipSuccess ||
        free < bytes + (1ull << 30)) return true;
    if (!engine_detail::alloc_vram(head_planes_, bytes / sizeof(uint32_t), allocations, err)) return false;
    head_radius_ = reinterpret_cast<float*>(head_planes_ + words);
    head_state_ = reinterpret_cast<GreedyState*>(head_radius_ + vocab);
    if (!engine_detail::exl3_status(hipMemsetAsync(head_state_, 0, sizeof(GreedyState), stream), err)) return false;
    launch(head_pack_, (vocab + 3) / 4, 1, stream, m.codes, m.group_scale, head_planes_, head_radius_,
           head_state_, vocab);
    top_budget_ = available - bytes;
    if (!check(err) || !engine_detail::exl3_status(hipStreamSynchronize(stream), err)) return false;
    head_ = &m;
    head_vocab_ = vocab;
    std::fprintf(stderr, "[uka] MIX1 greedy index: %u rows (%.2f MiB)\n", vocab, bytes / 1048576.0);
    return true;
}

// set_sampling calls this outside capture. Greedy-only workloads
// need no additional index. Keep the plan and actual free-space guards
// from index_head so KV, TWX and expert placement are unchanged.
bool Runtime::prepare_top_head(hipStream_t stream, std::vector<void*>& allocations, std::string& err) {
    constexpr unsigned words_per_row = 2048 * 4 / 32;
    if (!head_ || top_state_ || head_vocab_ > UINT32_MAX / words_per_row) return true;
    const size_t words = size_t(head_vocab_) * words_per_row;
    const size_t bytes = (words + head_vocab_) * sizeof(uint32_t) + sizeof(TopState);
    size_t free = 0, total = 0;
    if (bytes + (128ull << 20) > top_budget_ || hipMemGetInfo(&free, &total) != hipSuccess ||
        free < bytes + (1ull << 30)) return true;
    void* storage = nullptr;
    const auto st = hipMalloc(&storage, bytes);
    if (st == hipErrorOutOfMemory) {
        (void)hipGetLastError();
        return true;
    }
    if (!engine_detail::exl3_status(st, err)) return false;
    allocations.push_back(storage);
    top_planes_ = static_cast<uint32_t*>(storage);
    top_radius_ = reinterpret_cast<float*>(top_planes_ + words);
    auto* state = reinterpret_cast<TopState*>(top_radius_ + head_vocab_);
    if (!engine_detail::exl3_status(hipMemsetAsync(state, 0, sizeof(TopState), stream), err)) return false;
    launch(top_pack_, (head_vocab_ + 3) / 4, 1, stream, head_->codes, head_->group_scale, top_planes_,
           top_radius_, state, head_vocab_);
    if (!check(err) || !engine_detail::exl3_status(hipStreamSynchronize(stream), err)) return false;
    top_state_ = state;
    std::fprintf(stderr, "[uka] MIX1 top-k index: %u rows (%.2f MiB)\n", head_vocab_, bytes / 1048576.0);
    return true;
}

bool Runtime::top_head(const float* input, float* scores, int k, hipStream_t stream) {
    if (!head_ || !top_state_ || k <= 0 || k > 128) return false;
    const unsigned blocks = (head_vocab_ + 3) / 4;
    launch(top_start_, 1, 1, stream, input, top_state_);
    launch(top_score_, blocks, 1, stream, top_planes_, head_->group_scale, input, scores, head_vocab_);
    launch(top_seed_, head_vocab_ / 512, 1, stream, head_->codes, head_->group_scale, input, scores, top_state_);
    launch(top_kth_, 1, 1, stream, top_state_, unsigned(k));
    launch(head_refine_, blocks, 1, stream, head_->codes, head_->group_scale, input, scores, top_radius_,
           top_state_, head_vocab_);
    return true;
}

bool Runtime::greedy_head(const float* input, float* scores, hipStream_t stream) {
    if (!head_) return false;
    const unsigned blocks = (head_vocab_ + 3) / 4;
    launch(head_start_, 1, 1, stream, input, head_state_);
    launch(head_score_, blocks, 1, stream, head_planes_, head_->group_scale, input, scores, head_vocab_);
    launch(head_seed_, head_vocab_ / 512, 1, stream, head_->codes, head_->group_scale, input, scores, head_state_);
    launch(head_refine_, blocks, 1, stream, head_->codes, head_->group_scale, input, scores, head_radius_,
           head_state_, head_vocab_);
    return true;
}

void Runtime::launch_project(const DenseMatrix& m, const float* input, float* output, unsigned count,
                             unsigned rows, unsigned groups, hipStream_t stream) {
    if (m.g4 && count == 1 && groups == 4 && rows % 8 == 0) {
        launch(g4_down_, rows / 8, 1, stream, input, m.codes, m.group_scale, output, rows, groups, count);
    } else if (m.g4) {
        launch(g4_, (rows + 3) / 4, (count + 3) / 4, stream, input, m.codes,
               m.group_scale, output, rows, groups, count);
    } else if (m.bits == 8) {
        if (count == 1) {
            if ((groups <= 8 && rows >= 1024) || (i8_wmma_ && groups == 32 && rows == 2048)) {
                launch(i8_m1_r2_, (rows + 7) / 8, 1, stream, input, m.codes,
                       m.group_scale, output, rows, groups, count);
            } else if (groups >= 24) {
                launch_shared(i8_m1_lds_, (rows + 3) / 4, 1, size_t(groups) * BLOCK_K * sizeof(float),
                              stream, input, m.codes, m.group_scale, output, rows, groups, count);
            } else {
                launch(i8_m1_, (rows + 3) / 4, 1, stream, input, m.codes,
                       m.group_scale, output, rows, groups, count);
            }
        } else if (count == 2) {
            launch(i8_t2_, (rows + 3) / 4, 1, stream, input, m.codes,
                   m.group_scale, output, rows, groups, count);
        } else if (count > 4) {
            launch(i8_t8_, (rows + 3) / 4, (count + 7) / 8, stream, input, m.codes,
                   m.group_scale, output, rows, groups, count);
        } else {
            launch(i8_, (rows + 3) / 4, (count + 3) / 4, stream, input, m.codes,
                   m.group_scale, output, rows, groups, count);
        }
    } else {
        launch(mad1_[m.bits - 2], rows / 16, (count + 3) / 4, stream, input, m.codes,
               m.row_scale, m.group_scale, m.col_scale, output, rows, groups, m.run_tiles,
               m.state_mask, count);
    }
}

void Runtime::hc_prefill(const void* down, const void* up, const float* x, float* lo, float* mixed,
                         float* scratch, unsigned slot, bool first, hipStream_t stream) {
    // The unused 32 MiB gate buffer holds 16 MiB of activations followed
    // by two 8 MiB weight pairs (attention and FFN). No cross-layer cache.
    constexpr size_t matrix = 256 * 8192 / 2; // FP16 in float-sized units
    auto* packed_down = scratch + 1024 * 8192 / 2 + slot * 2 * matrix;
    auto* packed_up = packed_down + matrix;
    if (first) {
        launch(hc_pack_, 256 / 16, 8192 / 64, stream, down, packed_down, 256u, 8192u);
        launch(hc_pack_, 8192 / 16, 256 / 64, stream, up, packed_up, 8192u, 256u);
    }
    launch(hc_pack_, 1024 / 16, 8192 / 64, stream, x, scratch, 1024u, 8192u);
    launch(hc_down_silu_, 256 / 16, 1024 / 128, stream, packed_down, scratch, lo);
    launch(hc_up_, 2048 / 16, 1024 / 128, stream, packed_up, lo, x, mixed);
}

void Runtime::hc_down(const void* weights, const float* x, float* y, float* scratch, hipStream_t stream) {
    // The unused HC gate buffer holds 1024 x 8192 floats. Packing the
    // activation and weights consumes 16 + 4 MiB of its 32 MiB.
    auto* packed = scratch + 1024 * 8192 / 2;
    launch(hc_pack_, 256 / 16, 8192 / 64, stream, weights, packed, 256u, 8192u);
    launch(hc_pack_, 1024 / 16, 8192 / 64, stream, x, scratch, 1024u, 8192u);
    launch(hc_down_, 256 / 16, 1024 / 128, stream, packed, scratch, y);
}

void Runtime::project(const DenseMatrix& m, const float* x, float* y, unsigned tokens,
                      unsigned rows, unsigned cols, hipStream_t stream, bool prefill) {
    const SharedProjection one{&m, y, rows};
    project_shared(&one, 1, x, tokens, cols, stream, prefill);
}

void Runtime::project_shared(const SharedProjection* projections, unsigned count, const float* x,
                             unsigned tokens, unsigned cols, hipStream_t stream, bool prefill,
                             const float* swiglu_up) {
    const unsigned groups = cols / BLOCK_K;
    bool any_rotated = false;
    for (unsigned i = 0; i < count; ++i)
        any_rotated |= projections[i].matrix->rotated;
    for (unsigned off = 0; off < tokens; off += projection_batch_) {
        const auto rows_in_batch = std::min(projection_batch_, tokens - off);
        const auto* input = x + size_t(off) * cols;
        bool fuse_quant = prefill && use_int8_wmma(rows_in_batch);
        for (unsigned i = 0; fuse_quant && i < count; ++i)
            fuse_quant = projections[i].matrix->rotated && projections[i].matrix->bits == 8 &&
                         !projections[i].matrix->g4;
        if (any_rotated && !fuse_quant) {
            if (swiglu_up) {
                launch(swiglu_, (cols + 511) / 512, rows_in_batch, stream, input,
                       swiglu_up + size_t(off) * cols, rotate_, cols / 4, cols / 4);
            } else {
                rotate(input, rotate_, uint64_t(rows_in_batch) * groups, stream);
            }
            input = rotate_;
        }
        bool fused_i8 = rows_in_batch == 1 && count > 1;
        const bool g4 = projections[0].matrix->g4;
        unsigned total_rows = 0;
        for (unsigned i = 0; i < count; ++i) {
            fused_i8 &= projections[i].matrix->g4 == g4;
            fused_i8 &= projections[i].matrix->bits == 8 && projections[i].matrix->rotated;
            total_rows += projections[i].rows;
        }
        if (fused_i8) {
            mix::I8MultiProjection multi{};
            multi.count = count;
            for (unsigned i = 0; i < count; ++i) {
                multi.codes[i] = projections[i].matrix->codes;
                multi.scales[i] = projections[i].matrix->group_scale;
                multi.y[i] = projections[i].y + size_t(off) * projections[i].rows;
                multi.rows[i] = projections[i].rows;
            }
            launch(g4 ? g4_multi_ : i8_m1_multi_, (total_rows + 3) / 4, 1, stream,
                   reinterpret_cast<const float4*>(input), multi, groups, rows_in_batch);
        } else {
            const float* quantized = nullptr;
            for (unsigned i = 0; i < count; ++i) {
                const auto& p = projections[i];
                const auto* projection_input = p.matrix->rotated ? input : x + size_t(off) * cols;
                auto* output = p.y + size_t(off) * p.rows;
                if (prefill && p.matrix->bits == 8 && !p.matrix->g4 && use_int8_wmma(rows_in_batch)) {
                    if (projection_input != quantized) {
                        const uint64_t total_groups = uint64_t(rows_in_batch) * groups;
                        if (fuse_quant) {
                            const auto* up = swiglu_up ? swiglu_up + size_t(off) * cols : nullptr;
                            launch(i8_fwht_quant_, (total_groups + 3) / 4, 1, stream, input, up,
                                   i8_activation_, i8_activation_scales_, total_groups);
                        } else {
                            launch(i8_quant_, (total_groups + 3) / 4, 1, stream, projection_input,
                                   i8_activation_, i8_activation_scales_, total_groups);
                        }
                        quantized = projection_input;
                    }
                    const bool pack = pack_slots_ && rows_in_batch == 1024 &&
                        ((p.rows == 4096 && cols == 2048) || (p.rows == 2048 && cols == 4096));
                    const auto* codes = p.matrix->codes;
                    if (pack) {
                        unsigned slot = 0;
                        while (slot + 1 < pack_slots_ && packed_codes_[slot] && packed_codes_[slot] != codes)
                            ++slot;
                        auto* packed = reinterpret_cast<uint8_t*>(down_) + slot * pack_bytes;
                        if (packed_codes_[slot] != codes) {
                            launch(i8_pack_, p.rows / 16, groups, stream, codes, packed, p.rows, groups);
                            packed_codes_[slot] = codes;
                        }
                        codes = packed;
                    }
                    launch(pack ? i8_packed_wmma_ : i8_wmma_, (p.rows + 63) / 64, (rows_in_batch + 63) / 64, stream,
                           i8_activation_, i8_activation_scales_, codes,
                           p.matrix->group_scale, output, p.rows, groups, rows_in_batch);
                    if (status_ == hipSuccess) ++i8_wmma_launches_;
                } else if (prefill && p.matrix->bits == 8 && rows_in_batch >= 16 && p.rows % 16 == 0) {
                    launch(p.matrix->g4 ? g4_tile_ : i8_tile4_, p.rows / 16, (rows_in_batch + 7) / 8, stream, projection_input,
                           p.matrix->codes, p.matrix->group_scale, output, p.rows, groups, rows_in_batch);
                } else {
                    launch_project(*p.matrix, projection_input, output, rows_in_batch, p.rows, groups, stream);
                }
            }
        }
    }
}

void Runtime::embed(const Matrix& m, const int32_t* ids, int32_t token, float* out,
                    unsigned tokens, unsigned hidden, unsigned hc, hipStream_t stream) {
    launch(embed_, (hidden + 127) / 128, tokens, stream, m.codes, m.group_scale, ids, token,
           out, hidden, hc);
}

void Runtime::moe(const Expert* experts, const float* x, const int32_t* ids, const float* weights,
                  float* shared, unsigned tokens, unsigned hidden, unsigned ffn, unsigned top_k,
                  unsigned expert_count, hipStream_t stream, bool prefill) {
    packed_codes_.fill(nullptr);
    for (unsigned off = 0; off < tokens; off += moe_batch_) {
        const unsigned count = std::min(moe_batch_, tokens - off);
        const unsigned pairs = count * top_k;
        const auto* route_ids = ids + size_t(off) * top_k;
        const bool grouped = prefill && count >= 4;
        const unsigned width = group_wmma_ ? WmmaGroup::width : RoutedGroup::exact_width;
        const unsigned tiles = route_tiles(pairs, expert_count, width);
        if (grouped)
            launch_shared(group_routes_, 1, 1, 2 * (expert_count + 1) * sizeof(unsigned), stream,
                          route_ids, pairs, expert_count, groups_, group_count_, width);
        auto project = [&](unsigned rows, unsigned cols, float* out, bool down) {
            if (grouped) {
                constexpr unsigned height = 16;
                if (!group_wmma_)
                    launch(group_i8_, (rows + height - 1) / height, tiles, stream, experts, groups_, group_count_,
                           rotate_, out, rows, cols / BLOCK_K, top_k, expert_count, down);
                launch(group_wmma_ ? group_wmma_ : group_project_,
                       (rows + height - 1) / height, tiles, stream, experts, groups_, group_count_,
                       rotate_, out, rows, cols / BLOCK_K, top_k, expert_count, down);
            } else {
                const unsigned height = rows % 16 == 0 && (cols == 512 || cols == 2048) ? 8 : 4;
                launch(routed_, (rows + height - 1) / height, pairs, stream, experts, route_ids,
                       rotate_, out, rows, cols / BLOCK_K, top_k, expert_count, down);
            }
        };
        auto rotate_input = [&](const float* input, uint64_t groups) {
            launch(grouped && group_wmma_ ? fwht_half_ : fwht_, (groups + 3) / 4, 1, stream,
                   input, rotate_, groups);
        };
        rotate_input(x + size_t(off) * hidden, uint64_t(count) * (hidden / BLOCK_K));
        project(2 * ffn, hidden, gate_up_, false);
        launch(grouped && group_wmma_ ? swiglu_half_ : swiglu_, (ffn + 511) / 512, pairs, stream,
               gate_up_, gate_up_ + ffn, rotate_, ffn / 4, ffn / 2);
        project(hidden, ffn, down_, true);
        launch(reduce_, (hidden + 127) / 128, count, stream, down_, weights + size_t(off) * top_k,
               shared + size_t(off) * hidden, hidden, top_k);
    }
}
} // namespace uka::mix

namespace uka {
namespace {
using namespace mix;
using namespace engine_detail;
constexpr std::string_view text_prefix = "model.language_model.";
constexpr std::string_view ple_table = "per_layer_token_embd.weight";

struct TensorAlias {
    std::string_view engine_name;
    std::string_view source;
    uint64_t rows;
    uint64_t cols = 0; // vectors omit the K dimension
    bool add_one = false;
    bool negative_exp = false;
};

std::vector<TensorAlias> layer_aliases(const Qwen4ExpConfig& c, int layer) {
    const uint64_t h = c.embedding_length, r = c.hc_dim(), rank = c.hc_low_rank;
    const uint64_t ffn = c.expert_ffn_length, hv = c.ssm_time_step_rank;
    std::vector<TensorAlias> aliases{
        {"hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight", r, 0, true},
        {"hc_attn_down.weight", "attn_hyper_connection.input_mix_weight_down.weight", rank, r},
        {"hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight", r, rank},
        {"hc_attn_inject.weight", "attn_hyper_connection.block_inject_weight.weight", c.hc_count, r},
        {"hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight", r, 0, true},
        {"hc_ffn_down.weight", "mlp_hyper_connection.input_mix_weight_down.weight", rank, r},
        {"hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight", r, rank},
        {"hc_ffn_inject.weight", "mlp_hyper_connection.block_inject_weight.weight", c.hc_count, r},
        {"ffn_gate_inp.weight", "mlp.gate.weight", c.expert_count, h},
        {"ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", 1, h},
        {"ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight", ffn, h},
        {"ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight", ffn, h},
        {"ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight", h, ffn},
    };
    if (c.is_qsa_layer(layer)) {
        aliases.insert(aliases.end(), {
            {"attn_q.weight", "self_attn.q_proj.weight", c.qsa_q_width(), h},
            {"attn_k.weight", "self_attn.k_proj.weight", c.qsa_kv_width(), h},
            {"attn_v.weight", "self_attn.v_proj.weight", c.qsa_kv_width(), h},
            {"attn_output.weight", "self_attn.o_proj.weight", h, c.head_count * c.value_length},
            {"attn_q_norm.weight", "self_attn.q_norm.weight", c.key_length, 0, true},
            {"attn_k_norm.weight", "self_attn.k_norm.weight", c.key_length, 0, true},
            {"indexer.q_proj.weight", "self_attn.indexer.index_qk_proj.weight", c.indexer_qk_width(), h},
            {"indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight", c.indexer_key_length, 0, true},
            {"indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight", c.indexer_key_length, 0, true},
        });
    } else {
        aliases.insert(aliases.end(), {
            {"attn_qkv.weight", "linear_attn.in_proj_qkv.weight", c.gdn_qkv_width(), h},
            {"attn_gate.weight", "linear_attn.in_proj_z.weight", c.ssm_inner_size, h},
            {"ssm_conv1d.weight", "linear_attn.conv1d.weight", c.gdn_qkv_width(), 4},
            {"ssm_alpha.weight", "linear_attn.in_proj_a.weight", hv, h},
            {"ssm_beta.weight", "linear_attn.in_proj_b.weight", hv, h},
            {"ssm_dt.bias", "linear_attn.dt_bias", hv},
            {"ssm_a", "linear_attn.A_log", hv, 0, false, true},
            {"ssm_norm.weight", "linear_attn.norm.weight", c.ssm_state_size},
            {"ssm_out.weight", "linear_attn.out_proj.weight", h, c.ssm_inner_size},
        });
    }
    if (c.is_ple_layer(layer)) {
        aliases.insert(aliases.end(), {
            {"ple_key.weight", "ple.key_proj.weight", r, h},
            {"ple_value.weight", "ple.value_proj.weight", h, h},
            {"ple_norm_key.weight", "ple.norm_key.weight", r, 0, true},
            {"ple_norm_query.weight", "ple.norm_query.weight", r, 0, true},
            {"ple_norm_conv.weight", "ple.norm_conv.weight", r, 0, true},
            {"ple_conv1d.weight", "ple.conv1d.weight", r, 4},
        });
    }
    return aliases;
}

const MixEntry* find_layer(const MixReader& reader, unsigned layer, std::string_view suffix) {
    return reader.find_entry(std::string(text_prefix) + "layers." + std::to_string(layer) +
                             "." + std::string(suffix));
}

bool shape_is(const MixEntry& e, uint64_t rows, uint64_t cols, bool convolution = false) {
    const auto& d = e.record;
    if (convolution && d.rank == 3)
        return uint64_t(d.shape[0]) == rows && d.shape[1] == 1 && uint64_t(d.shape[2]) == cols;
    if (cols) return d.rank == 2 && e.rows == rows && e.cols == cols;
    return d.rank == 1 && uint64_t(d.shape[0]) == rows;
}

uint32_t dimension(const MixEntry* e, unsigned axis) {
    if (!e || e->record.rank <= axis || e->record.shape[axis] > (1 << 20))
        throw MixError("missing or unsupported MIX1 model dimension");
    return uint32_t(e->record.shape[axis]);
}

std::vector<uint64_t> ple_parameters(const MixReader& reader, std::string_view suffix) {
    const auto* e = find_layer(reader, 1, "ple.ple_embedding." + std::string(suffix));
    if (!e || e->record.rank != 1 || e->record.shape[0] > 64)
        throw MixError("missing or invalid MIX1 PLE parameter: " + std::string(suffix));
    const auto& enc = reader.encoding(e->index);
    if (std::string_view(enc.scheme) != "plain" || DType(enc.planes[0].dtype) != DType::i64)
        throw MixError("MIX1 PLE parameter must use plain i64: " + std::string(suffix));
    const auto bytes = reader.plane_span(e->index, 0);
    std::vector<uint64_t> out(bytes.size() / sizeof(uint64_t));
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

std::vector<uint8_t> permute_bf16_pairs(const void* data, uint64_t rows, uint64_t cols, unsigned stride) {
    const uint64_t units = cols / 4;
    const uint64_t chunk = 2 * stride;
    std::vector<uint8_t> out(rows * cols * sizeof(uint16_t));
    for (uint64_t row = 0; row < rows; ++row) {
        const uint8_t* src = static_cast<const uint8_t*>(data) + row * cols * sizeof(uint16_t);
        uint8_t* dst = out.data() + row * cols * sizeof(uint16_t);
        for (uint64_t base = 0; base < units; base += chunk) {
            for (uint64_t lane = 0; lane < stride; ++lane) {
                const uint64_t a = base + lane;
                const uint64_t b = base + lane + stride;
                const uint64_t o = base + 2 * lane;
                std::memcpy(dst + o * 8, src + a * 8, 8);
                std::memcpy(dst + (o + 1) * 8, src + b * 8, 8);
            }
        }
    }
    return out;
}

bool upload_bytes(const void* data, size_t bytes, void*& ptr, std::vector<void*>& allocations,
                  std::string& err) {
    uint8_t* device = nullptr;
    if (!alloc_vram(device, bytes, allocations, err)) return false;
    ptr = device;
    return exl3_status(hipMemcpy(ptr, data, bytes, hipMemcpyHostToDevice), err);
}

struct PackedMatrix {
    std::array<size_t, 4> offsets{};
    Matrix matrix{};
};

PackedMatrix layout_matrix(const MixReader& reader, const MixEntry& e, size_t& size) {
    const auto& enc = reader.encoding(e.index);
    const std::string_view scheme(enc.scheme);
    const bool i8 = scheme == "i8";
    if (!i8 && scheme != "mix.mad1")
        throw MixError("MIX1 inference cannot project " + std::string(scheme));
    PackedMatrix out;
    auto& m = out.matrix;
    m.bits = dtype_bits(DType(enc.planes[0].dtype));
    m.rotated = enc.transform[0] != '\0';
    if (!i8) {
        m.run_tiles = enc.planes[1].block[0] / 16;
        m.state_mask = (1u << enc.planes[1].block[1]) - 1;
        std::array<uint32_t, 2> ab{};
        auto params = reader.plane_span(e.index, 1);
        std::memcpy(ab.data(), params.data(), sizeof(ab));
        if (ab != std::array<uint32_t, 2>{MAD_A, MAD_B})
            throw MixError("MIX1 inference requires the canonical MAD1 constants");
    }
    for (int i = 0; i < enc.n_planes; ++i) {
        if (!i8 && i == 1) continue;
        size = (size + 255) & ~size_t(255);
        out.offsets[i] = size;
        size += reader.plane_span(e.index, i).size();
    }
    return out;
}

void pack_matrix(const MixReader& reader, const MixEntry& e, const PackedMatrix& layout,
                 std::span<uint8_t> buffer, unsigned workers = 1, bool g4 = false) {
    const auto& enc = reader.encoding(e.index);
    const bool i8 = layout.matrix.bits == 8;
    size_t end = 0;
    for (int i = 0; i < enc.n_planes; ++i) {
        if (!i8 && i == 1) continue;
        auto bytes = reader.plane_span(e.index, i);
        const size_t offset = layout.offsets[i] - layout.offsets[0];
        if (offset < end || offset > buffer.size() || bytes.size() > buffer.size() - offset)
            throw MixError("invalid MIX1 matrix extent");
        std::fill(buffer.begin() + end, buffer.begin() + offset, 0);
        auto dst = buffer.subspan(offset, bytes.size());
        end = offset + bytes.size();
        if (i == (i8 ? 1 : 2) || i == 3) {
            const bool grouped = DType(enc.planes[i].dtype) == DType::bf16;
            const size_t stride = grouped ? sizeof(uint16_t) : sizeof(float);
            for (size_t off = 0; off < bytes.size(); off += stride) {
                float scale;
                if (grouped) {
                    uint16_t raw;
                    std::memcpy(&raw, bytes.data() + off, sizeof(raw));
                    scale = std::bit_cast<float>(uint32_t(raw) << 16);
                } else {
                    std::memcpy(&scale, bytes.data() + off, sizeof(scale));
                }
                if (!std::isfinite(scale) || scale < 0)
                    throw MixError("invalid MIX1 scale in " + std::string(e.name));
            }
        }
        if (g4 && i == 0) {
            repack_i8_g4(bytes, dst);
        } else if (!i8 && i == 0) {
            repack_mad1_into(bytes, e.rows, e.cols, layout.matrix.bits, dst, workers);
        } else {
            std::memcpy(dst.data(), bytes.data(), bytes.size());
        }
    }
    std::fill(buffer.begin() + end, buffer.end(), 0);
}

Matrix device_matrix(const MixReader& reader, const MixEntry& e, const PackedMatrix& layout,
                     const uint8_t* base) {
    auto m = layout.matrix;
    m.codes = base + layout.offsets[0];
    const unsigned scale = m.bits == 8 ? 1 : 2;
    const auto& enc = reader.encoding(e.index);
    if (DType(enc.planes[scale].dtype) == DType::f32)
        m.row_scale = reinterpret_cast<const float*>(base + layout.offsets[scale]);
    else
        m.group_scale = reinterpret_cast<const uint16_t*>(base + layout.offsets[scale]);
    if (enc.n_planes == 4)
        m.col_scale = reinterpret_cast<const float*>(base + layout.offsets[3]);
    return m;
}
} // namespace

bool BpeTokenizer::load_from_mix(const mix::MixVocab& vocab, std::string& err) {
    // Qwen4 MIX1 exports Split -> ByteLevel -> ByteLevel decoder.
    if (vocab.header.kind != 1 || vocab.header.eos < 0 || vocab.header.add_bos ||
        vocab.header.add_eos || vocab.steps.size() != 3 || vocab.steps[0].kind != 33 ||
        vocab.steps[1].kind != 32 || vocab.steps[2].kind != 64 ||
        std::ranges::any_of(vocab.steps, [](const auto& step) { return step.flags != 0; })) {
        err = "Unsupported MIX1 Qwen4 vocabulary pipeline";
        return false;
    }
    eos_id_ = vocab.header.eos;
    pre_tokenizer_ = "qwen4";
    ignore_merges_ = false;
    id_to_piece_.assign(vocab.tokens.begin(), vocab.tokens.end());
    piece_to_id_.clear();
    merge_ranks_.clear();
    special_tokens_.clear();
    piece_to_id_.reserve(id_to_piece_.size());
    for (size_t i = 0; i < id_to_piece_.size(); ++i) {
        const auto& token = id_to_piece_[i];
        piece_to_id_[token] = int32_t(i);
        if (token.starts_with("<|") && token.ends_with("|>")) special_tokens_.push_back(token);
    }
    merge_ranks_.reserve(vocab.merges.size());
    for (size_t i = 0; i < vocab.merges.size(); ++i) {
        const auto [left, right] = vocab.merges[i];
        merge_ranks_.emplace(id_to_piece_[left] + " " + id_to_piece_[right], int32_t(i));
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.size() > b.size(); });
    return true;
}

bool UkaEngine::open_mix(const std::string& path, const std::string& ple_path, const std::string& twx_path, std::string& err) {
    mix_path_ = path;
    ple_path_ = ple_path;
    twx_path_ = twx_path;
    try {
        if (std::filesystem::exists(path + ".aria2"))
            throw MixError("MIX1 download is incomplete: " + path);
        auto parsed = MixReader::open(path, {.deep_validate = false, .strict_v1 = false});
        if (!parsed) throw MixError(parsed.error());
        auto& reader = *parsed;
        if (reader.string_at(reader.header().arch_id) != "qwen4exp" || !reader.vocab())
            throw MixError("MIX1 requires a qwen4exp text model with an embedded BPE vocabulary");
        if (!tok_.load_from_mix(*reader.vocab(), err)) return false;

        Qwen4ExpConfig c;
        c.vocab_size = tok_.vocab_size();
        const auto& vocab = reader.vocab()->header;
        c.eos_token_id = vocab.eos;
        c.bos_token_id = vocab.bos >= 0 ? vocab.bos : (vocab.pad_id >= 0 ? vocab.pad_id : vocab.eos);
        c.ple_eos_token_id = c.bos_token_id;
        c.embedding_length = dimension(reader.find_entry("lm_head.weight"), 1);
        c.hc_count = dimension(find_layer(reader, 0, "attn_hyper_connection.block_inject_weight.weight"), 0);
        c.hc_low_rank = dimension(find_layer(reader, 0, "attn_hyper_connection.input_mix_weight_down.weight"), 0);
        c.expert_count = dimension(find_layer(reader, 0, "mlp.gate.weight"), 0);
        c.expert_used_count = std::min(8u, c.expert_count);
        c.expert_ffn_length = dimension(find_layer(reader, 0, "mlp.shared_expert.gate_proj.weight"), 0);
        c.shared_ffn_length = c.expert_ffn_length;
        c.ssm_state_size = dimension(find_layer(reader, 0, "linear_attn.norm.weight"), 0);
        c.ssm_time_step_rank = dimension(find_layer(reader, 0, "linear_attn.A_log"), 0);
        c.ssm_inner_size = dimension(find_layer(reader, 0, "linear_attn.in_proj_z.weight"), 0);
        const auto qkv = dimension(find_layer(reader, 0, "linear_attn.in_proj_qkv.weight"), 0);
        if (qkv <= c.ssm_inner_size || (qkv - c.ssm_inner_size) % (2 * c.ssm_state_size))
            throw MixError("invalid MIX1 GDN geometry");
        c.ssm_group_count = (qkv - c.ssm_inner_size) / (2 * c.ssm_state_size);
        c.block_count = 0;
        c.full_attention_interval = 0;
        for (const auto& e : reader.entries()) {
            if (e.record.layer >= 0) c.block_count = std::max(c.block_count, uint32_t(e.record.layer) + 1);
        }
        for (unsigned l = 0; l < c.block_count; ++l) {
            if (find_layer(reader, l, "self_attn.q_proj.weight")) {
                c.full_attention_interval = l + 1;
                break;
            }
        }
        if (!c.full_attention_interval || c.block_count > 40 || c.expert_count > 256 ||
            c.embedding_length % 128 || c.embedding_length > 2048 || c.hc_count != 4 ||
            c.hc_low_rank > 256 || c.expert_ffn_length % 128 || c.expert_ffn_length > 512 ||
            c.ssm_state_size != 128 || c.ssm_time_step_rank > 32 ||
            c.ssm_inner_size != c.ssm_time_step_rank * c.ssm_state_size ||
            c.ssm_time_step_rank % c.ssm_group_count)
            throw MixError("unsupported MIX1 Qwen4-35B model geometry");
        c.raw_block_count = c.block_count;
        c.context_length = 4096;
        const unsigned qsa = c.full_attention_interval - 1;
        c.key_length = c.value_length = dimension(find_layer(reader, qsa, "self_attn.q_norm.weight"), 0);
        c.head_count = dimension(find_layer(reader, qsa, "self_attn.q_proj.weight"), 0) / (2 * c.key_length);
        c.head_count_kv = dimension(find_layer(reader, qsa, "self_attn.k_proj.weight"), 0) / c.key_length;
        if (c.key_length != 256 || !c.head_count || !c.head_count_kv ||
            c.head_count > 16 || c.head_count % c.head_count_kv)
            throw MixError("unsupported MIX1 QSA geometry");

        c.disable_ple = ple_path.empty();
        std::optional<PleQ8Model> ple;
        if (!c.disable_ple) {
            if (std::filesystem::exists(ple_path + ".aria2"))
                throw MixError("PLE download is incomplete: " + ple_path);
            auto loaded = PleQ8Model::load(ple_path);
            if (!loaded) throw MixError(loaded.error());
            const auto shape = loaded->shape(ple_table);
            c.ple_layer_multipliers = ple_parameters(reader, "layer_multipliers");
            c.ple_head_offsets = ple_parameters(reader, "ngram_heads_offsets");
            c.ple_head_vocab_sizes = ple_parameters(reader, "ngram_heads_vocab_sizes");
            const size_t heads = c.ple_head_offsets.size();
            if (!shape || !heads || heads % 2 || c.embedding_length % heads ||
                shape->columns != c.embedding_length / heads ||
                c.ple_head_vocab_sizes.size() != heads || c.ple_layer_multipliers.size() != 3 ||
                c.block_count < 2)
                throw MixError("MIX1 and external PLE dimensions disagree");
            for (size_t i = 0; i < heads; ++i) {
                if (!c.ple_head_vocab_sizes[i] || c.ple_head_offsets[i] >= shape->rows ||
                    c.ple_head_vocab_sizes[i] > shape->rows - c.ple_head_offsets[i])
                    throw MixError("MIX1 PLE hash table exceeds the external tensor");
            }
            c.ple_heads_per_ngram = heads / 2;
            c.ple_embd_len = shape->columns;
            c.ple_layers = {1};
            ple.emplace(std::move(*loaded));
        }

        if (!twx_path.empty()) {
            std::vector<int32_t> qsa_layers;
            for (uint32_t layer = 0; layer < c.block_count; ++layer)
                if (c.is_qsa_layer(layer)) qsa_layers.push_back(int32_t(layer));
            const auto digest = compute_indexer_sha256_xestrata_gguf(
                reader, qsa_layers, c.indexer_key_length, c.indexer_head_count, c.embedding_length);
            if (!digest) throw MixError("MIX1 indexer digest: " + digest.error());
            const TwxVerifyOptions verify{
                .expected_layers = c.qsa_layer_count(),
                .expected_dim = c.indexer_key_length,
                .expected_rot = c.rope_dim,
                .expected_proj = 64,
                .expected_flags = 2,
                .expected_indexer_sha256 = *digest,
            };
            auto twx = TwxModel::load(twx_path, verify);
            if (!twx) throw MixError(twx.error());
            twx_model_.emplace(std::move(*twx));
        }
        model_.cfg_ = c;
        model_.meta_.emplace("tokenizer.chat_template", std::string(reader.vocab()->chat_template));
        mix_ = std::make_shared<Runtime>();
        mix_->reader.emplace(std::move(reader));
        mix_->ple = std::move(ple);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}


bool UkaEngine::upload_twx(std::string& err) {
    if (!twx_model_) return true;
    const auto& twx = *twx_model_;
    if (twx.dim() != 128 || twx.proj() != 64 || twx.rot() != 64) {
        err = "MIX1 Twindex currently requires TWX1 geometry dim=128 proj=64 rot=64";
        return false;
    }
    const size_t layers = twx.layers(), dim = twx.dim(), proj = twx.proj();
    std::vector<float> mean(layers * dim), proj_a(layers * proj * dim), proj_bt(layers * proj * dim);
    for (size_t l = 0; l < layers; ++l) {
        const auto layer = twx.layer(l);
        if (!layer) { err = "internal TWX1 layer access failure"; return false; }
        std::copy(layer->mean.begin(), layer->mean.end(), mean.begin() + l * dim);
        std::copy(layer->projection.begin(), layer->projection.end(), proj_a.begin() + l * proj * dim);
        for (size_t d = 0; d < dim; ++d)
            for (size_t p = 0; p < proj; ++p)
                proj_bt[l * proj * dim + p * dim + d] = layer->synthesis[d * proj + p];
    }
    void* mean_dev = nullptr;
    void* proj_a_dev = nullptr;
    void* proj_bt_dev = nullptr;
    if (!upload_bytes(mean.data(), mean.size() * sizeof(float), mean_dev, vram_allocs_, err) ||
        !upload_bytes(proj_a.data(), proj_a.size() * sizeof(float), proj_a_dev, vram_allocs_, err) ||
        !upload_bytes(proj_bt.data(), proj_bt.size() * sizeof(float), proj_bt_dev, vram_allocs_, err))
        return false;
    d_twx_mean_ = static_cast<float*>(mean_dev);
    d_twx_proj_a_ = static_cast<float*>(proj_a_dev);
    d_twx_proj_bt_ = static_cast<float*>(proj_bt_dev);
    twx_enabled_ = true;
    std::fprintf(stderr, "[uka] Twindex enabled: layers=%u dim=%u proj=%u rot=%u flags=%u\n",
                 twx.layers(), twx.dim(), twx.proj(), twx.rot(), twx.flags());
    return true;
}

bool UkaEngine::upload_mix_tensor(const std::string& name, DeviceTensor& dst, std::string& err) {
    try {
        const auto& reader = *mix_->reader;
        const auto& c = model_.config();
        std::string source(text_prefix);
        TensorAlias alias{};
        int layer = -1;
        if (name == "output.weight") {
            source = "lm_head.weight";
            alias = {{}, {}, dimension(reader.find_entry(source), 0), c.embedding_length};
        } else if (name == "token_embd.weight") {
            source += "embed_tokens.weight";
            alias = {{}, {}, dimension(reader.find_entry(source), 0), c.embedding_length};
        } else if (name == "output_hc_norm.weight") {
            source += "hyper_connection_mixer.hc_norm.weight";
            alias = {{}, {}, c.hc_dim(), 0, true};
        } else if (name == "output_hc_down.weight") {
            source += "hyper_connection_mixer.input_mix_weight_down.weight";
            alias = {{}, {}, c.hc_low_rank, c.hc_dim()};
        } else if (name == "output_hc_up.weight") {
            source += "hyper_connection_mixer.input_mix_weight_up.weight";
            alias = {{}, {}, c.hc_dim(), c.hc_low_rank};
        } else if (name.starts_with("blk.")) {
            const auto dot = name.find('.', 4);
            layer = std::stoi(name.substr(4, dot - 4));
            const auto aliases = layer_aliases(c, layer);
            const auto found = std::ranges::find(aliases, name.substr(dot + 1), &TensorAlias::engine_name);
            if (found == aliases.end()) throw MixError("unsupported MIX1 tensor: " + name);
            alias = *found;
            source += "layers." + std::to_string(layer) + "." + std::string(alias.source);
        }
        const auto* e = reader.find_entry(source);
        const bool conv = name.ends_with("conv1d.weight");
        if (!e || !shape_is(*e, alias.rows, alias.cols, conv) ||
            (layer >= 0 && e->record.layer != layer))
            throw MixError("missing or wrong-shaped MIX1 tensor: " + source);
        const auto& enc = reader.encoding(e->index);
        const bool embedding = name == "token_embd.weight";
        const bool head = name == "output.weight";
        if ((embedding || head) && e->rows < c.vocab_size)
            throw MixError("MIX1 vocabulary exceeds " + source);
        if (std::string_view(enc.scheme) == "plain") {
            auto plain = std::get<PlainDecode>(decode_entry(reader, e->index));
            if (embedding || (plain.dtype != DType::bf16 && plain.dtype != DType::f32))
                throw MixError("unsupported plain MIX1 dtype for " + source);
            std::vector<float> values;
            if (plain.dtype == DType::bf16) {
                values = std::move(plain.float32);
            } else {
                values.resize(plain.array.size() / sizeof(float));
                std::memcpy(values.data(), plain.array.data(), plain.array.size());
            }
            for (float& x : values) {
                if (alias.add_one) x += 1.0f;
                if (alias.negative_exp) x = -std::exp(x);
                if (!std::isfinite(x)) throw MixError("nonfinite plain MIX1 tensor: " + source);
            }
            dst.type = TensorType::F32;
            dst.nbytes = values.size() * sizeof(float);
            if (!upload_bytes(values.data(), dst.nbytes, dst.ptr, vram_allocs_, err)) return false;
            const bool hyper_matrix = alias.source.find("input_mix_weight") != std::string_view::npos ||
                                      alias.source.find("block_inject_weight") != std::string_view::npos;
            if (hyper_matrix && plain.dtype == DType::bf16 && !alias.add_one && !alias.negative_exp) {
                const unsigned stride = e->rows <= 512 ? 256 : 32;
                const uint64_t units = e->cols / 4;
                if ((e->cols & 3) == 0 && units % (2 * stride) == 0) {
                    auto packed = permute_bf16_pairs(plain.array.data(), e->rows, e->cols, stride);
                    if (!upload_bytes(packed.data(), packed.size(), dst.bf16_mirror, vram_allocs_, err))
                        return false;
                }
            }
            if (dst.bf16_mirror) dst.bf16_mirror_nbytes = plain.array.size();
            return true;
        }
        if (!alias.cols || conv || alias.negative_exp || alias.add_one ||
            name.ends_with("ffn_gate_inp_shexp.weight"))
            throw MixError("MIX1 tensor must be plain: " + source);
        if (embedding && (std::string_view(enc.scheme) != "i8" || enc.transform[0]))
            throw MixError("MIX1 embedding requires unrotated group i8");
        if (head && e->rows != c.vocab_size && std::string_view(enc.scheme) != "i8")
            throw MixError("MIX1 padded output requires group i8");
        size_t bytes = 0;
        const auto layout = layout_matrix(reader, *e, bytes);
        std::vector<uint8_t> packed(bytes);
        // Prefill projects only the final row through the output head.
        // It can always use the exact four-group decode layout. Other
        // projections still need the original row layout for i8 WMMA.
        const bool g4 = layout.matrix.bits == 8 && e->cols % 512 == 0 &&
            (head || (!prefill_wmma_.int8 && (name.ends_with("attn_qkv.weight") ||
                name.ends_with("attn_gate.weight") || name.ends_with("ffn_down_shexp.weight"))));
        pack_matrix(reader, *e, layout, packed, 8, g4);
        // Only the tiled MAD1 layout is a legal IQR view; group i8 keeps its
        // own row layout and is not claimed by the contract.
        if (!g4 && layout.matrix.bits != 8 && std::string_view(enc.scheme) == "mix.mad1")
            hcp_proofs_.push_back({int64_t(e->rows), int64_t(e->cols), int(layout.matrix.bits),
                                   uint64_t(reader.plane_span(e->index, 0).size()), 0});
        void* dev = nullptr;
        if (!upload_bytes(packed.data(), packed.size(), dev, vram_allocs_, err)) return false;
        mix_->projections.push_back({{device_matrix(reader, *e, layout, static_cast<const uint8_t*>(dev)), g4},
                                     mix_.get(), uint32_t(e->rows), uint32_t(e->cols)});
        dst.ptr = &mix_->projections.back();
        dst.type = TensorType::MIX1;
        dst.nbytes = bytes;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool UkaEngine::upload_mix_experts(int layer, std::span<uint8_t*, 2> buffers, std::span<hipEvent_t, 2> events,
                                   size_t capacity, std::string& err) {
    try {
        const auto& reader = *mix_->reader;
        const auto& c = model_.config();
        const size_t count = size_t(c.expert_count) * 2;
        std::vector<const MixEntry*> entries(count);
        std::vector<PackedMatrix> layouts(count);
        size_t bytes = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto* entry = reader.find_expert(layer, i / 2, i % 2);
            const bool down = (i % 2) != 0;
            if (!entry || !shape_is(*entry, down ? c.embedding_length : 2 * c.expert_ffn_length,
                                     down ? c.expert_ffn_length : c.embedding_length))
                throw MixError("missing or wrong-shaped MIX1 expert at layer " + std::to_string(layer) +
                               ", expert " + std::to_string(i / 2));
            entries[i] = entry;
            layouts[i] = layout_matrix(reader, *entry, bytes);
            if (!layouts[i].matrix.rotated) throw MixError("MIX1 routed experts require fwht128");
        }
        for (size_t i = 0; i < count; ++i)
            hcp_proofs_.push_back({int64_t(entries[i]->rows), int64_t(entries[i]->cols),
                                   int(layouts[i].matrix.bits),
                                   uint64_t(reader.plane_span(entries[i]->index, 0).size()), 0});
        auto offset = [&](size_t i) { return i < count ? layouts[i].offsets[0] : bytes; };
        auto pack = [&](size_t begin, size_t end, uint8_t* dst) {
            std::array<std::exception_ptr, 8> failures{};
            std::atomic<size_t> next{begin};
            {
                std::vector<std::jthread> threads;
                for (size_t worker = 0; worker < std::min(end - begin, failures.size()); ++worker) {
                    threads.emplace_back([&, worker] {
                        try {
                            for (size_t i = next++; i < end; i = next++) {
                                auto* matrix = dst + (offset(i) - offset(begin));
                                pack_matrix(reader, *entries[i], layouts[i], {matrix, offset(i + 1) - offset(i)});
                            }
                        } catch (...) {
                            failures[worker] = std::current_exception();
                        }
                    });
                }
            }
            for (const auto& failure : failures) if (failure) std::rethrow_exception(failure);
        };
        // Reuse the loader's pinned buffers. A transfer owns its buffer
        // until the recorded event completes. Keep whole matrices together
        // so each worker writes its final IQR layout directly into staging.
        bool staged = buffers[0] && buffers[1];
        for (size_t i = 0; staged && i < count; ++i)
            staged = offset(i + 1) - offset(i) <= capacity;
        uint8_t* dev = nullptr;
        if (!alloc_vram(dev, bytes, vram_allocs_, err)) return false;
        if (staged) {
            auto stream = rt_.primary_xfer_stream();
            bool used[2]{};
            int slot = 0;
            for (size_t begin = 0; begin < count; slot ^= 1) {
                size_t end = begin + 1;
                while (end < count && offset(end + 1) - offset(begin) <= capacity) ++end;
                if (used[slot] && !exl3_status(hipEventSynchronize(events[slot]), err)) return false;
                pack(begin, end, buffers[slot]);
                if (!exl3_status(hipMemcpyAsync(dev + offset(begin), buffers[slot], offset(end) - offset(begin),
                                                hipMemcpyHostToDevice, stream), err) ||
                    !exl3_status(hipEventRecord(events[slot], stream), err)) return false;
                used[slot] = true;
                begin = end;
            }
            if (!exl3_status(hipStreamSynchronize(stream), err)) return false;
        } else {
            std::vector<uint8_t> packed(bytes);
            pack(0, count, packed.data());
            if (!exl3_status(hipMemcpy(dev, packed.data(), bytes, hipMemcpyHostToDevice), err)) return false;
        }
        std::vector<Expert> descriptors(c.expert_count);
        for (size_t i = 0; i < count; ++i) {
            auto& matrix = i % 2 ? descriptors[i / 2].down : descriptors[i / 2].gate_up;
            matrix = device_matrix(reader, *entries[i], layouts[i], dev);
        }
        void* table = nullptr;
        if (!upload_bytes(descriptors.data(), descriptors.size() * sizeof(Expert), table, vram_allocs_, err))
            return false;
        layers_[layer].mix_experts = static_cast<Expert*>(table);
        std::fprintf(stderr, "[uka] MIX1 layer %d/%u resident (%.1f MiB routed experts)\n",
                     layer + 1, c.block_count, bytes / 1048576.0);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool UkaEngine::lookup_mix_ple(const int32_t ctx[3], float* output, std::string& err) {
    const auto& c = model_.config();
    if (!mix_->ple) return true;
    std::array<uint64_t, 64> ids{};
    uint64_t hash = uint64_t(ctx[0]) * c.ple_layer_multipliers[0];
    size_t head = 0;
    for (unsigned n = 1; n < c.ple_ngram_size; ++n) {
        hash ^= uint64_t(ctx[n]) * c.ple_layer_multipliers[n];
        for (unsigned j = 0; j < c.ple_heads_per_ngram; ++j, ++head)
            ids[head] = c.ple_head_offsets[head] + hash % c.ple_head_vocab_sizes[head];
    }
    const auto result = mix_->ple->lookup(ple_table, std::span(ids).first(head),
                                         {output, c.embedding_length});
    if (!result) err = result.error();
    return result.has_value();
}

void UkaEngine::embed_mix(const int32_t* ids, int32_t token, float* out, int batch, hipStream_t stream, int hc) {
    const auto& c = model_.config();
    const auto& p = *static_cast<const Runtime::Projection*>(w_token_embd_.ptr);
    mix_->embed(p.matrix, ids, token, out, batch, c.embedding_length, hc < 0 ? c.hc_count : unsigned(hc), stream);
}

void UkaEngine::record_mix_experts(int layer, const float* x, const int32_t* ids, const float* weights,
                                  float* shared, int batch, hipStream_t stream, bool prefill) {
    const auto& c = model_.config();
    mix_->moe(layers_[layer].mix_experts, x, ids, weights, shared, batch, c.embedding_length,
              c.expert_ffn_length, c.expert_used_count, c.expert_count, stream, prefill);
}

int UkaEngine::verify_route_capacity() const {
    return mix_ ? int(mix_->moe_batch()) : kMaxVerifyT;
}

// The future owns one chunk of CPU-only work. Keep it last so that an
// early return joins the worker before destroying its buffers.
struct UkaEngine::MixPleWindow {
    std::span<const int32_t> next;
    std::vector<float> rows;
    int32_t prev[2];
    std::string error;
    std::future<bool> ready;
};

bool UkaEngine::prepare_mix_ple(MixPleWindow& window, std::span<const int32_t> tokens,
                                float* output, std::string& err) {
    const size_t hidden = model_.config().embedding_length;
    if (window.ready.valid()) {
        const bool ok = window.ready.get();
        std::copy_n(window.prev, 2, ple_prev_);
        if (!ok) {
            err = std::move(window.error);
            return false;
        }
        if (window.rows.size() != tokens.size() * hidden) {
            err = "Unexpected MIX1 PLE window length";
            return false;
        }
        std::copy(window.rows.begin(), window.rows.end(), output);
    } else if (!compute_ple_batch(tokens, output, err)) {
        return false;
    }
    // The two predecessors are already committed for this chunk. Keep
    // the next lookup private until the next batch reaches this point.
    if (window.next.size() >= 128) {
        std::copy_n(ple_prev_, 2, window.prev);
        window.ready = std::async(std::launch::async, [this, &window, next = window.next, hidden] {
            window.rows.resize(next.size() * hidden);
            return compute_mix_ple_rows(next, window.rows.data(), window.prev, window.error);
        });
    }
    return true;
}

bool UkaEngine::prefill_mix(const std::vector<int32_t>& tokens, int32_t& next, std::string& err,
                            int fixed_prefix_pos, const std::vector<int>* branch_points,
                            const std::vector<VisionInjection>* vis_injs) {
    if (tokens.size() > size_t(max_seq_ - cur_pos_) ||
        std::ranges::any_of(tokens, [&](int32_t id) { return id < 0 || uint32_t(id) >= tok_.vocab_size(); })) {
        err = "MIX1 prompt exceeds context or contains an invalid token";
        return false;
    }
    if (!verify_ready_ && !init_verify_scratch(0, err)) return false;
    // Absolute end of this prompt: aligned prefill checkpoints are taken at the
    // last alignment boundary before it (cur_pos_ is the chunk end, not this).
    const int abs_end_pos = cur_pos_ + int(tokens.size());
    // Deliberate chat boundaries end chunks exactly and realign to the 1024-row
    // grid, so a chunk sequence depends only on absolute positions. Without
    // boundaries (raw completions) this is the legacy fixed-size chunker.
    std::vector<int> boundaries;
    if (branch_points) boundaries = *branch_points;
    if (fixed_prefix_pos > 0) boundaries.push_back(fixed_prefix_pos);
    const int branch_pos = branch_points
        ? last_interior_branch_point(*branch_points, cur_pos_, abs_end_pos) : 0;
    const uint64_t wmma_before = mix_->int8_wmma_launches();
    // Batch only whole aligned groups with no intermediate capture or
    // checkpoint. Short tails and multi-turn boundaries keep their old grid.
    // Local Twindex is updated inside the same ordered 1024-row calls as
    // before. Only the independent expert routes span multiple chunks.
    const int bundle = verify_route_capacity();
    const bool layer_first = (!vis_injs || vis_injs->empty()) && bundle > kMixPrefillRows &&
        !mtp_.is_loaded() && !dflash2_.is_loaded() && !twx_helper_ && !kv_int8_ &&
        !std::getenv("UKA_BATCH_SERIAL") && prefill_checkpoint_alignment() == bundle;
    auto plan = [&](int pos) {
        const int left = abs_end_pos - pos;
        if (!left) return 0;
        return layer_first
            ? layer_first_prefill_rows(pos, left, kMixPrefillRows, bundle, boundaries)
            : boundary_prefill_chunk_rows(pos, left, kMixPrefillRows, boundaries, kMixPrefillRows);
    };
    MixPleWindow window;
    const bool overlap = mix_->ple && !model_.config().disable_ple && !std::getenv("UKA_BATCH_SERIAL");
    std::vector<int32_t> chunk, unused;
    for (size_t off = 0; off < tokens.size();) {
        const size_t count = plan(cur_pos_);
        chunk.assign(tokens.begin() + off, tokens.begin() + off + count);
        off += count;
        // The MIX1 prompt is executed through the verify batch, so the chunk is
        // the prefill shape the contract has to key.
        hcp_observe_prefill(int(count), cur_pos_);
        if (overlap)
            window.next = std::span(tokens).subspan(off, plan(cur_pos_ + int(count)));
        if (!verify_tokens_batch(chunk, unused, err, true, off == tokens.size(), vis_injs,
                                 int(off - count), overlap ? &window : nullptr)) return false;
        if (dflash2_.is_loaded() &&
            !dflash2_.commit_context(v_dflash_cap_, int(count), cur_pos_ - int(count), rt_.primary_stream(), err))
            return false;
        if (mtp_.is_loaded()) {
            // Same contract as the GGUF prefill: MTP position p consumes
            // (token[p + 1], R[p]). The final prompt row has no successor yet;
            // its exact residual seeds the first draft through d_R_.
            const auto ps = rt_.primary_stream();
            const int hc_dim = int(model_.config().hc_dim());
            const int sync = off == tokens.size() ? int(count) - 1 : int(count);
            if (sync > 0 && !mtp_.prefill_kv_batch(tokens.data() + (off - count) + 1, vb_R_,
                                                   cur_pos_ - int(count), sync, ps, err))
                return false;
            if (!gpu_status(hipMemcpyAsync(d_R_, vb_R_ + size_t(count - 1) * hc_dim,
                                           size_t(hc_dim) * sizeof(float), hipMemcpyDeviceToDevice, ps), err))
                return false;
        }
        const size_t hist_base = cached_tokens_.size();
        cached_tokens_.insert(cached_tokens_.end(), chunk.begin(), chunk.end());
        hist_note_appended(hist_base, count);
        if (suffix_drafter_) suffix_drafter_->append_tokens(chunk.data(), count);
        note_ngram_tokens(chunk.data(), count);
        maybe_save_aligned_prefill_checkpoint(abs_end_pos, vis_injs && !vis_injs->empty(), fixed_prefix_pos, branch_pos,
                                              branch_points && !branch_points->empty() ? branch_points->back() : 0);
        report_prefill_progress(off, tokens.size());
    }
    if (mix_->use_int8_wmma(kMixPrefillRows)) {
        const auto launches = mix_->int8_wmma_launches() - wmma_before;
        std::fprintf(stderr, "[uka] MIX1 integer WMMA prefill launches: %llu (prompt tokens: %zu)\n",
                     static_cast<unsigned long long>(launches), tokens.size());
    }
    next = use_host_sampling() ? sample_from_logits(d_logits_, int(tok_.vocab_size()), rt_.primary_stream())
                               : *s_next_tok_;
    if (next < 0) { err = "sampling failed or no eligible token"; return false; }
    return true;
}

bool UkaEngine::check_mix(std::string& err) {
    if (!mix_ || mix_->check(err)) return true;
    gpu_failed_ = true;
    return false;
}

} // namespace uka
