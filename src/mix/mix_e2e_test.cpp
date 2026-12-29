#include "test_fixture.hpp"
#include "uka/engine.hpp"
#include "uka/mix_ref_decode.hpp"
#include "uka/qwen4_kernels.hpp"

#include <cmath>
#include <deque>
#include <cstring>
#include <iostream>
#include <numeric>
#include <ranges>
#include <unordered_map>

#ifdef UKA_TEST_NATIVE_SHIM
void fail_next_capture();
extern "C" bool uka_test_replayed_fixed_ib(hipGraphExec_t);
#endif

namespace uka {
struct MixE2eAccess {
    static std::array<float, 2> logits(const UkaEngine& engine, int tree_row = -1) {
        std::array<float, 2> out{};
        const auto* source = tree_row < 0 ? engine.d_logits_ : engine.v_logits_ + 2 * tree_row;
        mix::test::check(hipMemcpy(out.data(), source, sizeof(out),
                                  hipMemcpyDeviceToHost) == hipSuccess, "copy MIX1 logits");
        return out;
    }

    static void check_ple_batch(UkaEngine& engine, std::span<const int32_t> prompt) {
        using mix::test::check;
        const size_t hidden = engine.model_.config().embedding_length;
        std::string err;
        // Cross both the serial cutoff and uneven partition boundaries
        // with live history from the preceding call.
        engine.reset_state();
        int32_t prev[] = {engine.ple_prev_[0], engine.ple_prev_[1]};
        for (size_t rows : {3, 127, 128, 129, 511, 1024}) {
            std::vector<float> expected(rows * hidden), actual(rows * hidden);
            for (size_t i = 0; i < rows; ++i)
                check(engine.compute_ple_host(prompt[i], expected.data() + i * hidden, prev, err), err);
            check(engine.compute_ple_batch(prompt.first(rows), actual.data(), err), err);
            check(!std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)),
                  "batched PLE rows must match serial lookup");
            check(prev[0] == engine.ple_prev_[0] && prev[1] == engine.ple_prev_[1], "batched PLE history");
            prompt = prompt.subspan(rows);
        }
        engine.reset_state();
    }

    static void check_bundle(UkaEngine& engine, const std::vector<int32_t>& prompt) {
        using mix::test::check;
        std::string err;
        int32_t pred = -1;
        check(engine.warm_prefill_scratch(err), err);
        check(engine.verify_route_capacity() == 4096, "expected four WMMA chunks");
        auto run = [&](int width, const std::vector<int>* branches = nullptr) {
            engine.reset_state();
            for (int start = 0; start < 4096; start += width) {
                std::vector<int32_t> chunk(prompt.begin() + start, prompt.begin() + start + width);
                check(engine.prefill_tokens(chunk, pred, err, nullptr, 0, branches), err);
            }
            check(engine.cur_pos() == 4096, "layer-first prefill position");
            const auto& cfg = engine.model_.config();
            std::vector<unsigned char> result;
            auto snapshot = [&](auto* data, size_t count) {
                const size_t pos = result.size(), bytes = sizeof(*data) * count;
                result.resize(pos + bytes);
                check(hipMemcpy(result.data() + pos, data, bytes, hipMemcpyDeviceToHost) == hipSuccess,
                      "download layer-first state");
            };
            snapshot(engine.d_logits_, 2);
            snapshot(engine.ple_hist_dev_, size_t(cfg.hc_dim()) * 9);
            for (size_t l = 0; l < engine.layers_.size(); ++l) {
                if (engine.layers_[l].is_qsa) {
                    snapshot(engine.k_cache_[l], size_t(4096) * cfg.head_count_kv * cfg.key_length);
                    snapshot(engine.v_cache_[l], size_t(4096) * cfg.head_count_kv * cfg.value_length);
                } else {
                    snapshot(engine.gdn_state_[l], size_t(cfg.ssm_state_size) * cfg.ssm_inner_size);
                    snapshot(engine.gdn_conv_state_[l], size_t(engine.gdn_width_) * 3);
                }
            }
            return result;
        };
        const auto short_chunks = run(1024);
        const auto bundle = run(4096);
        check(run(4096) == bundle, "default WMMA prefill must repeat bit-exactly");
        for (const auto& branches : {std::vector<int>{2048}, std::vector<int>{3072}})
            check(run(4096, &branches) == short_chunks, "chat bundles preserve state at grid boundaries");
        check(short_chunks == bundle, "layer-first logits and state must match separate WMMA chunks");
    }

    static void check_t2_rollback(UkaEngine& engine, const std::vector<int32_t>& prompt) {
        using mix::test::check;
        std::string err;
        int32_t next = -1;
        engine.reset_state();
        check(engine.prefill_tokens(prompt, next, err), err);
        check(engine.forward_token(0, next, err), err);
        std::array<std::array<float, 2>, 2> reference;
        for (auto& row : reference) {
            check(engine.forward_token(1, next, err), err);
            row = logits(engine);
        }

        // Reject the second row and overwrite its tentative KV with token 1.
        engine.reset_state();
        check(engine.prefill_tokens(prompt, next, err), err);
        check(engine.init_verify_scratch(2, err), err);
        const int pos = engine.cur_pos();
        const int32_t prev[] = {engine.ple_prev_[0], engine.ple_prev_[1]};
        const std::vector<int32_t> tokens{0, 0};
        std::vector<int32_t> preds;
        check(engine.verify_tokens_batch(tokens, preds, err), err);
        check(engine.rollback_verified_state(pos, 1, prev, tokens, engine.rt_.primary_stream(), err), err);
        check(engine.cur_pos() == pos + 1, "T=2 rollback position");
        for (const auto& row : reference) {
            check(engine.forward_token(1, next, err), err);
            const auto actual = logits(engine);
            check(std::memcmp(row.data(), actual.data(), sizeof(actual)) == 0, "T=2 rollback logits");
        }
    }

#ifdef UKA_TEST_NATIVE_SHIM
    static void check_fixed_graph(UkaEngine& engine) {
        using mix::test::check;
        std::string err;
        int32_t next = -1;
        check(engine.mix_single_ib_, "fixed graph missing after model load");
        engine.reset_state();
        check(engine.forward_token(0, next, err), err);
        check(uka_test_replayed_fixed_ib(engine.mix_token_graph_), "missing first IB replay");
        const auto reference = logits(engine);
        engine.reset_state();
        // MIX1 does not normally alternate pools. Inject a stale captured parity.
        engine.mix_token_graph_parity_ ^= 1;
        check(engine.forward_token(0, next, err), err);
        const auto replay = logits(engine);
        check(uka_test_replayed_fixed_ib(engine.mix_token_graph_) &&
              engine.mix_token_graph_parity_ == engine.gdn_parity_ &&
              !std::memcmp(reference.data(), replay.data(), sizeof(reference)), "stale GDN parity");
        auto sp = engine.sampling_;
        fail_next_capture();
        sp.repetition_penalty = 1.1f;
        engine.set_sampling(sp);
        check(!engine.mix_single_ib_ && !engine.mix_token_graph_, "penalty retained stale IB");
        sp.repetition_penalty = 1.0f;
        engine.set_sampling(sp);
        check(engine.mix_single_ib_, "penalty reset did not rebuild IB");
    }
#endif

    static void check_filter_rebuild(UkaEngine& engine) {
        // The fixture has only ASCII tokens. Mark the greedy winner after
        // configure so replay must use the newly bound mask and penalty.
        std::string err;
        int32_t winner = -1;
        engine.reset_state();
        mix::test::check(engine.forward_token(0, winner, err), err);
        mix::test::check(winner == 0 || winner == 1, "fixture winner");
        uint8_t mask[2]{};
        mask[winner] = 1;
        const bool had_graph = engine.mix_token_graph_ != nullptr;
        for (const bool jis2013 : {false, true}) {
          for (const bool hard : {false, true}) {
            mix::test::check(engine.configure_zh_filter(hard, jis2013, err), err);
            mix::test::check(!had_graph || engine.mix_token_graph_, "token graph recaptured");
            mix::test::check(hipMemcpy(engine.d_ban_mask_, mask, sizeof(mask), hipMemcpyHostToDevice)
                             == hipSuccess, "fixture mask");
            engine.reset_state();
            int32_t next = -1;
            mix::test::check(engine.forward_token(0, next, err), err);
            mix::test::check(next == 1 - winner, "MIX1 replay ignored updated ban mask");
          }
        }
#ifdef UKA_TEST_NATIVE_SHIM
        if (had_graph) {
            fail_next_capture();
            mix::test::check(engine.configure_zh_filter(true, false, err), err);
            mix::test::check(!engine.mix_token_graph_, "failed capture retained stale graph");
            engine.reset_state();
            int32_t next = -1;
            mix::test::check(engine.forward_token(0, next, err) && next == winner, "layer fallback");
        }
#endif
    }

    static bool verify_tree(UkaEngine& engine, const TreeSpec& spec, std::string& err) {
        std::vector<int32_t> predictions;
        return engine.ensure_tree_scratch(err) && engine.verify_tree_exl3(spec, predictions, err);
    }
};
} // namespace uka

namespace {
using namespace uka;
using namespace uka::mix;
using namespace uka::mix::test;

constexpr int H = 256, FFN = 128, HC = 4, RANK = 128, EXPERTS = 6;

template<class T>
auto allocate(size_t count) {
    T* ptr = nullptr;
    check(hipMalloc(&ptr, count * sizeof(T)) == hipSuccess, "allocate test buffer");
    return std::unique_ptr<T, void(*)(T*)>(ptr, [](T* p) { (void)hipFree(p); });
}

void check_index_pools() {
    constexpr int count = 1031, stride = 640, width = 128;
    constexpr size_t elements = ((count + 3) / 4) * width;
    std::vector<int32_t> positions(count);
    std::iota(positions.begin(), positions.end(), 0);
    std::vector<float> input(size_t(count) * stride), gamma(width, 1.0f);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = float(int(scramble(i) % 65537) - 32768) * 0x1p-15f;
    auto upload = []<class T>(const std::vector<T>& data) {
        auto ptr = allocate<T>(data.size());
        check(hipMemcpy(ptr.get(), data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess,
              "upload index fixture");
        return ptr;
    };
    auto x = upload(input);
    auto norm = upload(gamma);
    auto pos = upload(positions);
    auto serial = allocate<__half>(elements);
    auto batched = allocate<__half>(elements);
    for (int t = 0; t < count; ++t)
        kernels::launch_qsa_decode_pool_key(x.get() + t * stride, norm.get(), serial.get(),
                                            pos.get() + t, 64, 10000.0f, 1e-6f, nullptr);
    int start = 0;
    for (int rows : {3, 1024, 2, 2}) {
        kernels::launch_qsa_prefill_pool_keys(x.get() + start * stride, norm.get(), batched.get(),
                                              pos.get() + start, rows, stride, 64, 10000.0f, 1e-6f, nullptr);
        start += rows;
    }
    std::vector<uint16_t> a(elements), b(elements);
    check(hipGetLastError() == hipSuccess && hipDeviceSynchronize() == hipSuccess &&
          hipMemcpy(a.data(), serial.get(), elements * sizeof(__half), hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(b.data(), batched.get(), elements * sizeof(__half), hipMemcpyDeviceToHost) == hipSuccess &&
          a == b, "FP16 pooled keys differ across partial and full chunks");
}

void check_bf16_batch() {
    constexpr int max_tokens = 33;
    // These are already in the decoder's packed layout. Exercise both
    // reduction geometries, the fused injection, and partial token tiles.
    for (const auto [rows, cols, ni] : {std::array{256, 2048, 4}, std::array{256, 2048, 0},
                                       std::array{516, 256, 0}, std::array{1024, 256, 0}}) {
        const size_t w_size = size_t(rows + ni) * cols;
        const size_t y_size = size_t(rows + ni) * max_tokens;
        std::vector<uint16_t> weights(w_size);
        std::vector<float> x(size_t(max_tokens) * cols);
        for (size_t i = 0; i < weights.size(); ++i)
            weights[i] = uint16_t(0x3B00 + scramble(i) % 512) ^ ((scramble(i + 7) & 1) << 15);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = float(int(scramble(i + 19) % 65537) - 32768) * 0x1p-15f;
        const auto w = allocate<uint16_t>(w_size);
        const auto input = allocate<float>(x.size());
        const auto out = allocate<float>(y_size);
        check(hipMemcpy(w.get(), weights.data(), w_size * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess,
              "upload BF16 test weights");
        check(hipMemcpy(input.get(), x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess,
              "upload BF16 test activations");
        const auto* wi = ni ? w.get() + size_t(rows) * cols : nullptr;
        auto* inject = ni ? out.get() + size_t(rows) * max_tokens : nullptr;
        std::vector<float> reference(y_size), actual(y_size);
        auto read = [&](std::vector<float>& dst) {
            check(hipGetLastError() == hipSuccess && hipDeviceSynchronize() == hipSuccess &&
                  hipMemcpy(dst.data(), out.get(), y_size * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "read BF16 projection output");
        };
        for (int t = 0; t < max_tokens; ++t) {
            const auto* row = input.get() + size_t(t) * cols;
            auto* y = out.get() + size_t(t) * rows;
            if (ni) kernels::launch_hc_down_silu_inject_bf16(w.get(), wi, row, y, inject + t * ni,
                                                            rows, ni, cols, HC, nullptr);
            else kernels::launch_gemv_bf16_exact(w.get(), row, y, rows, cols, nullptr);
        }
        read(reference);
        for (int t = 2; t <= max_tokens; ++t) {
            check(hipMemset(out.get(), 0xff, y_size * sizeof(float)) == hipSuccess,
                  "poison BF16 batch output");
            kernels::launch_gemv_bf16_exact_batch(w.get(), wi, input.get(), out.get(), inject,
                                                 rows, ni, cols, HC, t, nullptr);
            read(actual);
            check(std::memcmp(reference.data(), actual.data(), size_t(t) * rows * sizeof(float)) == 0 &&
                  std::memcmp(reference.data() + max_tokens * rows, actual.data() + max_tokens * rows,
                              size_t(t) * ni * sizeof(float)) == 0, "BF16 batch output bitwise parity");
        }
    }
    std::cout << "BF16 HC batch bitwise parity T=2..33\n";
}

struct ModelFixture {
    std::deque<std::string> names;
    std::vector<Tensor> tensors;

    Tensor& add(std::string name, std::vector<int64_t> shape, int layer, std::string_view scheme,
                std::string_view transform = {}, int expert = -1, int slot = -1) {
        names.push_back(std::move(name));
        return tensors.emplace_back(Tensor{names.back(), scheme, transform, std::move(shape),
                                          layer, expert, slot, {}, {}});
    }

    void plain(std::string name, int layer, std::vector<int64_t> shape, float multiplier, float bias = 0) {
        size_t n = 1;
        for (const auto d : shape) n *= d;
        Buffer data;
        for (size_t i = 0; i < n; ++i) {
            const int q = int(scramble(uint32_t(i + names.size() * 1009)) % 33) - 16;
            append(data, multiplier * q + bias);
        }
        add(std::move(name), std::move(shape), layer, "plain")
            .plane({"codes", DType::f32, 1, 1}, std::move(data));
    }

    void quant(std::string name, int layer, int rows, int cols, unsigned bits, bool rotate = true,
               int expert = -1, int slot = -1) {
        const unsigned seed = unsigned(names.size()) * 1777;
        auto& t = add(std::move(name), {rows, cols}, layer, bits == 8 ? "i8" : "mix.mad1",
                      rotate ? "fwht128" : "", expert, slot);
        Buffer scales, codes;
        if (bits == 8) {
            for (int i = 0; i < rows * cols; ++i) append(codes, int8_t(int(scramble(i + seed) % 45) - 22));
            for (int i = 0; i < rows * (cols / 128); ++i)
                append(scales, uint16_t(rotate ? 0x3900 : 0x3B80));
            t.plane({"codes", DType::i8, 1, 1}, std::move(codes));
            t.plane({"scale", DType::bf16, 1, 128}, std::move(scales));
        } else {
            constexpr DType types[]{DType::u2, DType::u3, DType::u4, DType::u5, DType::u6};
            t.plane({"codes", types[bits - 2], 1, 1}, make_codes(rows, cols, bits));
            Buffer ab;
            append(ab, MAD_A);
            append(ab, MAD_B);
            t.plane({"trellis.madg", DType::u32, 16, 12, 1, 2}, std::move(ab));
            for (int i = 0; i < rows; ++i) append(scales, float(1 + scramble(i + seed) % 5) * 0x1p-18f);
            t.plane({"scale", DType::f32, 1, 0}, std::move(scales));
        }
    }

    void integers(std::string name, const std::vector<int64_t>& values) {
        Buffer data;
        for (auto v : values) append(data, v);
        add(std::move(name), {int64_t(values.size())}, -1, "plain")
            .plane({"codes", DType::i64, 1, 1}, std::move(data));
    }

    explicit ModelFixture(bool invalid = false) {
        const std::string prefix = "model.language_model.";
        quant("lm_head.weight", -1, 2, H, 8, false);
        quant(prefix + "embed_tokens.weight", -1, 2, H, 8, false);
        const std::string mixer = prefix + "hyper_connection_mixer.";
        plain(mixer + "hc_norm.weight", -1, {H * HC}, 0);
        quant(mixer + "input_mix_weight_down.weight", -1, RANK, H * HC, 6);
        quant(mixer + "input_mix_weight_up.weight", -1, H * HC, RANK, 8);
        const std::string ple = prefix + "layers.1.ple.ple_embedding.";
        integers(ple + "layer_multipliers", {17, 37, 71});
        integers(ple + "ngram_heads_offsets", {0, 3, 6, 9, 12, 15, 18, 21});
        integers(ple + "ngram_heads_vocab_sizes", {3, 3, 3, 3, 3, 3, 3, 3});
        for (int layer = 0; layer < 2; ++layer) {
            const std::string p = prefix + "layers." + std::to_string(layer) + ".";
            for (const std::string hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
                plain(p + hc + "hc_norm.weight", layer, {H * HC}, 0x1p-12f);
                quant(p + hc + "input_mix_weight_down.weight", layer, RANK, H * HC, 8);
                quant(p + hc + "input_mix_weight_up.weight", layer, H * HC, RANK, 3);
                plain(p + hc + "block_inject_weight.weight", layer, {HC, H * HC}, 0x1p-8f, 0.08f);
            }
            if (layer == 0) {
                const std::string g = p + "linear_attn.";
                plain(g + "A_log", layer, {2}, 0x1p-6f);
                plain(g + "dt_bias", layer, {2}, 0x1p-5f);
                plain(g + "norm.weight", layer, {128}, 0x1p-8f, 1.0f);
                plain(g + "conv1d.weight", layer, {512, 1, 4}, 0x1p-6f);
                plain(g + "in_proj_a.weight", layer, {2, H}, 0x1p-11f);
                plain(g + "in_proj_b.weight", layer, {2, H}, 0x1p-11f);
                quant(g + "in_proj_qkv.weight", layer, 512, H, 8);
                quant(g + "in_proj_z.weight", layer, 256, H, 4);
                quant(g + "out_proj.weight", layer, H, 256, 8);
            } else {
                const std::string q = p + "self_attn.";
                plain(q + "q_norm.weight", layer, {256}, 0x1p-12f);
                plain(q + "k_norm.weight", layer, {256}, 0x1p-12f);
                quant(q + "q_proj.weight", layer, 512, H, 8);
                quant(q + "k_proj.weight", layer, 256, H, 5);
                quant(q + "v_proj.weight", layer, 256, H, 8);
                quant(q + "o_proj.weight", layer, H, invalid ? 128 : 256, 8);
                for (const char* norm : {"key", "query", "conv"})
                    plain(p + "ple.norm_" + norm + ".weight", layer, {H * HC}, 0x1p-12f);
                plain(p + "ple.conv1d.weight", layer, {H * HC, 1, 4}, 0x1p-7f);
                quant(p + "ple.key_proj.weight", layer, H * HC, H, 8);
                quant(p + "ple.value_proj.weight", layer, H, H, 8);
            }
            plain(p + "mlp.gate.weight", layer, {EXPERTS, H}, 0x1p-9f);
            plain(p + "mlp.shared_expert_gate.weight", layer, {1, H}, 0x1p-10f);
            quant(p + "mlp.shared_expert.gate_proj.weight", layer, FFN, H, 8);
            quant(p + "mlp.shared_expert.up_proj.weight", layer, FFN, H, 2);
            quant(p + "mlp.shared_expert.down_proj.weight", layer, H, FFN, 8);
            for (int e = 0; e < EXPERTS; ++e) {
                constexpr unsigned rates[] = {2, 3, 4, 5, 6, 8};
                auto ep = p + "mlp.experts." + std::to_string(e);
                quant(ep + ".gate_up_proj", layer, 2 * FFN, H, rates[e], true, e, 0);
                quant(ep + ".down_proj", layer, H, FFN, rates[EXPERTS - e - 1], true, e, 1);
            }
        }
        std::ranges::sort(tensors, [](const Tensor& a, const Tensor& b) {
            return std::tuple(a.layer, a.expert >= 0, a.expert < 0 ? a.name : std::string_view{}, a.expert, a.slot) <
                   std::tuple(b.layer, b.expert >= 0, b.expert < 0 ? b.name : std::string_view{}, b.expert, b.slot);
        });
    }
};

Buffer ple_gguf() {
    Buffer out{'G', 'G', 'U', 'F'};
    append(out, uint32_t(3));
    append(out, uint64_t(1));
    append(out, uint64_t(0));
    const std::string_view name = "per_layer_token_embd.weight";
    append(out, uint64_t(name.size()));
    out.insert(out.end(), name.begin(), name.end());
    append(out, uint32_t(2));
    append(out, uint64_t(32));
    append(out, uint64_t(24));
    append(out, uint32_t(8));
    append(out, uint64_t(0));
    align(out, 32);
    for (int row = 0; row < 24; ++row) {
        append(out, uint16_t(0x2400));
        for (int col = 0; col < 32; ++col)
            append(out, int8_t(int(scramble(row * 32 + col) % 21) - 10));
    }
    return out;
}
// Independent scalar model for this fixture. It reads the serialized
// tensors through the Phase 1 decoder and multiplies unrotated weights.
struct CpuModel {
    using Vec = std::vector<double>;
    std::unordered_map<std::string, Vec> weights;
    std::unordered_map<std::string, size_t> columns;
    std::vector<Vec> keys, values, conv_history, ple_history;
    Vec state = Vec(2 * 128 * 128);
    int last = 0, previous = 0;

    explicit CpuModel(const MixReader& reader) {
        for (const auto& e : reader.entries()) {
            auto decoded = decode_entry(reader, e.index);
            Vec w;
            if (const auto* q = std::get_if<QuantDecode>(&decoded)) {
                w.assign(q->w.begin(), q->w.end());
            } else {
                const auto& raw = std::get<PlainDecode>(decoded);
                if (raw.dtype != DType::f32) continue;
                for (size_t j = 0; j < raw.array.size(); j += 4) {
                    float value;
                    std::memcpy(&value, raw.array.data() + j, 4);
                    w.push_back(value);
                }
            }
            const std::string name(e.name);
            if ((name.ends_with("norm.weight") && !name.ends_with("linear_attn.norm.weight")) ||
                name.find(".ple.norm_") != std::string::npos) {
                for (auto& x : w) x += 1;
            } else if (name.ends_with("A_log")) {
                for (auto& x : w) x = -std::exp(x);
            }
            columns.emplace(name, e.cols);
            weights.emplace(name, std::move(w));
        }
    }

    static double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }
    static double silu(double x) { return x * sigmoid(x); }
    static double dot(std::span<const double> x, std::span<const double> y) {
        return std::inner_product(x.begin(), x.end(), y.begin(), 0.0);
    }

    Vec project(const std::string& name, std::span<const double> x) const {
        const auto& w = weights.at(name);
        const auto k = columns.at(name);
        check(k == x.size(), "CPU projection shape");
        Vec y(w.size() / k);
        for (size_t r = 0; r < y.size(); ++r)
            y[r] = dot(x, std::span(w).subspan(r * k, k));
        return y;
    }

    static void normalize(std::span<double> x, std::span<const double> gamma, int width, bool rms = true) {
        for (size_t off = 0; off < x.size(); off += width) {
            auto row = x.subspan(off, width);
            const double scale = 1 / std::sqrt(dot(row, row) / (rms ? width : 1) + 1e-6);
            for (int i = 0; i < width; ++i)
                row[i] *= scale * (gamma.empty() ? 1 : gamma[(off + i) % gamma.size()]);
        }
    }

    Vec read_hc(const std::string& p, const Vec& residual, Vec* inject = nullptr) const {
        auto x = residual;
        normalize(x, weights.at(p + "hc_norm.weight"), H);
        auto low = project(p + "input_mix_weight_down.weight", x);
        for (auto& v : low) v = silu(v / HC);
        const auto gate = project(p + "input_mix_weight_up.weight", low);
        if (inject) *inject = project(p + "block_inject_weight.weight", x);
        Vec out(H);
        for (int c = 0; c < HC; ++c)
            for (int j = 0; j < H; ++j)
                out[j] += x[c * H + j] * sigmoid(gate[c * H + j]) / HC;
        return out;
    }

    static void write_hc(Vec& residual, const Vec& x, const Vec& inject) {
        for (int i = 0; i < H * HC; ++i)
            residual[i] += x[i % H] * (2 * sigmoid(inject[i / H] / HC));
    }

    Vec moe(const std::string& p, const Vec& x) const {
        auto logits = project(p + "gate.weight", x);
        double sum = 0;
        for (double& logit : logits) sum += logit = std::exp(logit);
        auto shared = project(p + "shared_expert.gate_proj.weight", x);
        const auto up = project(p + "shared_expert.up_proj.weight", x);
        for (int j = 0; j < FFN; ++j) shared[j] = silu(shared[j]) * up[j];
        auto y = project(p + "shared_expert.down_proj.weight", shared);
        const double gate = sigmoid(project(p + "shared_expert_gate.weight", x)[0]);
        for (auto& v : y) v *= gate;
        for (int e = 0; e < EXPERTS; ++e) {
            const auto ep = p + "experts." + std::to_string(e);
            auto gu = project(ep + ".gate_up_proj", x);
            for (int j = 0; j < FFN; ++j) gu[j] = silu(gu[j]) * gu[FFN + j];
            const auto expert = project(ep + ".down_proj", std::span(gu).first(FFN));
            for (int j = 0; j < H; ++j) y[j] += expert[j] * logits[e] / sum;
        }
        return y;
    }

    Vec gdn(const std::string& p, const Vec& x) {
        const auto qkv = project(p + "in_proj_qkv.weight", x);
        const auto& conv = weights.at(p + "conv1d.weight");
        Vec mixed(qkv.size());
        for (size_t j = 0; j < mixed.size(); ++j) {
            double v = qkv[j] * conv[j * 4 + 3];
            for (int age = 1; age <= 3 && size_t(age) <= conv_history.size(); ++age)
                v += conv_history[conv_history.size() - age][j] * conv[j * 4 + 3 - age];
            mixed[j] = silu(v);
        }
        conv_history.push_back(qkv);
        auto q = std::span(mixed).first(128);
        auto k = std::span(mixed).subspan(128, 128);
        normalize(q, {}, 128, false);
        normalize(k, {}, 128, false);
        const auto alpha = project(p + "in_proj_a.weight", x);
        const auto beta = project(p + "in_proj_b.weight", x);
        const auto z = project(p + "in_proj_z.weight", x);
        Vec y(H);
        for (int h = 0; h < 2; ++h) {
            const double dt = alpha[h] + weights.at(p + "dt_bias")[h];
            const double decay = std::exp(weights.at(p + "A_log")[h] * std::log1p(std::exp(dt)));
            for (int j = 0; j < 128; ++j) {
                auto col = std::span(state).subspan((h * 128 + j) * 128, 128);
                const double delta = (mixed[256 + h * 128 + j] - decay * dot(col, k)) * sigmoid(beta[h]);
                for (int i = 0; i < 128; ++i) col[i] = col[i] * decay + k[i] * delta;
                y[h * 128 + j] = dot(col, q) / std::sqrt(128.0);
            }
        }
        normalize(y, weights.at(p + "norm.weight"), 128);
        for (int j = 0; j < H; ++j) y[j] *= sigmoid(z[j]);
        return project(p + "out_proj.weight", y);
    }

    Vec qsa(const std::string& p, const Vec& x) {
        const auto qfull = project(p + "q_proj.weight", x);
        Vec q(qfull.begin(), qfull.begin() + H);
        auto k = project(p + "k_proj.weight", x);
        auto v = project(p + "v_proj.weight", x);
        auto norm_rope = [&](Vec& row, const char* name) {
            normalize(row, weights.at(p + name), H);
            for (int i = 0; i < 32; ++i) {
                const double angle = keys.size() * std::pow(1e7, -i / 32.0);
                const double a = row[i], b = row[i + 32];
                row[i]      = a * std::cos(angle) - b * std::sin(angle);
                row[i + 32] = a * std::sin(angle) + b * std::cos(angle);
            }
            for (auto& c : row) c = double(_Float16(c));
        };
        norm_rope(q, "q_norm.weight");
        norm_rope(k, "k_norm.weight");
        for (auto& c : v) c = double(_Float16(c));
        keys.push_back(std::move(k));
        values.push_back(std::move(v));
        Vec y(H);
        double sum = 0;
        for (size_t i = 0; i < keys.size(); ++i) {
            const double score = std::exp(dot(q, keys[i]) / std::sqrt(double(H)));
            sum += score;
            for (int j = 0; j < H; ++j) y[j] += score * values[i][j];
        }
        for (int j = 0; j < H; ++j) y[j] *= sigmoid(qfull[H + j]) / sum;
        return project(p + "o_proj.weight", y);
    }

    void ple(const std::string& p, int token, Vec& residual) {
        Vec input(H);
        const unsigned second = token * 17 ^ last * 37;
        const unsigned third = second ^ (last == 0 ? 0 : previous) * 71;
        for (int head = 0; head < 8; ++head) {
            const unsigned row = head * 3 + (head < 4 ? second : third) % 3;
            for (int col = 0; col < 32; ++col)
                input[head * 32 + col] = (int(scramble(row * 32 + col) % 21) - 10) / 64.0;
        }
        previous = last;
        last = token;
        auto key = project(p + "key_proj.weight", input);
        auto query = residual;
        normalize(key, weights.at(p + "norm_key.weight"), H);
        normalize(query, weights.at(p + "norm_query.weight"), H);
        const auto value = project(p + "value_proj.weight", input);
        Vec gated(H * HC);
        for (int c = 0; c < HC; ++c) {
            const double d = dot(std::span(key).subspan(c * H, H), std::span(query).subspan(c * H, H)) /
                             std::sqrt(double(H));
            const double gate = sigmoid(std::copysign(std::sqrt(std::max(std::abs(d), 1e-6)), d));
            for (int j = 0; j < H; ++j) gated[c * H + j] = value[j] * gate;
        }
        auto norm = gated;
        normalize(norm, weights.at(p + "norm_conv.weight"), H);
        const auto& conv = weights.at(p + "conv1d.weight");
        for (int j = 0; j < H * HC; ++j) {
            double v = norm[j] * conv[j * 4 + 3];
            for (int age = 3; age <= 9 && size_t(age) <= ple_history.size(); age += 3)
                v += ple_history[ple_history.size() - age][j] * conv[j * 4 + 3 - age / 3];
            residual[j] += gated[j] + silu(v);
        }
        ple_history.push_back(std::move(norm));
    }

    Vec forward(int token) {
        const std::string prefix = "model.language_model.";
        const auto& embedding = weights.at(prefix + "embed_tokens.weight");
        Vec r(H * HC), inject;
        for (int c = 0; c < HC; ++c)
            std::copy_n(embedding.begin() + token * H, H, r.begin() + c * H);
        for (int l = 0; l < 2; ++l) {
            const auto p = prefix + "layers." + std::to_string(l) + ".";
            if (l == 1) ple(p + "ple.", token, r);
            const auto a = read_hc(p + "attn_hyper_connection.", r, &inject);
            write_hc(r, l == 0 ? gdn(p + "linear_attn.", a) : qsa(p + "self_attn.", a), inject);
            const auto f = read_hc(p + "mlp_hyper_connection.", r, &inject);
            write_hc(r, moe(p + "mlp.", f), inject);
        }
        return project("lm_head.weight", read_hc(prefix + "hyper_connection_mixer.", r));
    }
};

} // namespace

#ifdef UKA_TEST_NATIVE_SHIM
extern "C" bool uka_test_capture_guards();
void check_native_transfers();
void check_offload_wait();
void check_native_errors(uka::UkaEngine&, const std::string&);
#endif

int main(int argc, [[maybe_unused]] char** argv) try {
#ifdef UKA_TEST_NATIVE_SHIM
    if (argc == 2 && std::string_view(argv[1]) == "--offload-wait") {
        check_offload_wait();
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--capture-guards")
        return uka_test_capture_guards() ? 0 : 1;
#endif
    if (argc != 1) return 2;
    setenv("UKA_MIX_PF_WMMA", "0", 1);
    setenv("UKA_INT8_WMMA_PREFILL", "0", 1);
    setenv("UKA_NO_FUSED_LMHEAD", "1", 1);
    const TempFile file, bad_file, ple;
    // The CLI and loader use the .mix extension to select the backend.
    const auto path = std::string(file.path) + ".mix";
    const auto bad_path = std::string(bad_file.path) + ".mix";
    struct RemoveFixtures {
        std::string first, second;
        ~RemoveFixtures() { ::unlink(first.c_str()); ::unlink(second.c_str()); }
    } cleanup{path, bad_path};
    file.write(Fixture(ModelFixture().tensors, true).file);
    bad_file.write(Fixture(ModelFixture(true).tensors, true).file);
    ple.write(ple_gguf());
    std::filesystem::rename(file.path, path);
    std::filesystem::rename(bad_file.path, bad_path);

    UkaEngine engine;
    std::string err;
    check(!engine.load(bad_path, 512, 0, err, false, false, {}, {}, ple.path), "wrong-shaped model must fail");
    check(err.find("self_attn.o_proj") != std::string::npos, err);
    check(engine.load(path, 4096, 0, err, false, false, {}, {}, ple.path), err);
    check(engine.tokenizer().encode("ab") == std::vector<int32_t>{0, 1}, "MIX1 embedded BPE");
    check(engine.tokenizer().decode(std::vector<int32_t>{0, 1}) == "ab", "MIX1 embedded BPE decode");
    engine.set_sampling(SamplingParams{.temperature = 0.0f, .seed = 42});
    check(engine.warm_prefill_scratch(err), err);
#ifdef UKA_TEST_NATIVE_SHIM
    check_native_transfers();
#endif
    check_bf16_batch();
    check_index_pools();
    std::vector<int32_t> prompt(67), forced(25);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t(scramble(i) % 2);
    for (size_t i = 0; i < forced.size(); ++i) forced[i] = int32_t(scramble(i + 99) % 2);
    auto reader = MixReader::open(path, {.deep_validate = false, .strict_v1 = false});
    check(reader.has_value(), reader ? "" : reader.error());
    CpuModel cpu(*reader);
    CpuModel::Vec reference;
    for (int32_t id : prompt) reference = cpu.forward(id);
    int32_t pred = -1;
    for (const auto id : prompt)
        check(engine.prefill_tokens({id}, pred, err), err);
    const auto serial_prefill = MixE2eAccess::logits(engine);
    const int32_t serial_next = pred;
    engine.reset_state();
    check(engine.prefill_tokens(prompt, pred, err), err);
    const auto batched_prefill = MixE2eAccess::logits(engine);
    check(pred == serial_next &&
          std::memcmp(serial_prefill.data(), batched_prefill.data(), sizeof(batched_prefill)) == 0,
          "67-row MIX1 prefill logits differ from one-row prefill");
    double max_abs = 0;
    auto compare_cpu = [&] {
        const auto actual = MixE2eAccess::logits(engine);
        for (size_t i = 0; i < actual.size(); ++i) {
            const double abs = std::abs(actual[i] - reference[i]);
            max_abs = std::max(max_abs, abs);
            check(std::isfinite(actual[i]) && abs <= 3e-4 + 1e-3 * std::abs(reference[i]),
                  "CPU logit mismatch: GPU=" + std::to_string(actual[i]) +
                  " CPU=" + std::to_string(reference[i]));
        }
        check(pred == int(std::max_element(reference.begin(), reference.end()) - reference.begin()),
              "CPU greedy logit parity");
    };
    compare_cpu();
    for (int i = 0; i < 8; ++i) {
        reference = cpu.forward(forced[i]);
        check(engine.forward_token(forced[i], pred, err), err);
        compare_cpu();
    }
    std::cout << "CPU reference 9 rows max_abs=" << max_abs << '\n';
    for (const bool tree : {false, true}) {
        for (const int width : {2, 3, 4, 5, 6, 7, 8}) {
            UkaEngine::TeacherForcedMetrics metrics;
            check(engine.teacher_forced_metrics(prompt, forced, tree, width, 24, metrics, err), err);
            std::cout << (tree ? "Tree" : "Linear") << " width=" << width << " rows=" << metrics.rows
                      << " top1=" << metrics.top1_agree << " max_abs=" << metrics.max_abs << '\n';
            check(metrics.rows == 24 && metrics.top1_agree == 24 && metrics.bitwise_equal_rows == 24 && metrics.max_abs == 0,
                  "serial/verify logit parity");
        }
    }

    MixE2eAccess::check_t2_rollback(engine, prompt);
    TreeSpec tree{};
    tree.n_nodes = 8;
    tree.base_pos = int32_t(prompt.size());
    const int parents[] = {-1, 0, 0, 1, 1, 2, 2, 3};
    const int dfs[] = {0, 1, 3, 7, 4, 2, 5, 6};
    tree.leaf_mask = (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7);
    tree.valid_mask = (1u << 8) - 1u;
    for (int n = 0; n < tree.n_nodes; ++n) {
        const int parent = parents[n];
        tree.parent[n] = parent;
        tree.depth[n] = parent < 0 ? 0 : tree.depth[parent] + 1;
        tree.max_depth = std::max(tree.max_depth, tree.depth[n]);
        tree.tokens[n] = n % 2;
        tree.path_indices[n] = dfs[n];
        tree.position_ids[n] = tree.base_pos + tree.depth[n];
        tree.ancestor_mask[n] = (1u << n) | (parent < 0 ? 0 : tree.ancestor_mask[parent]);
        int ancestor = n;
        for (int tap = 3; tap >= 0; --tap) {
            tree.conv_src[n][tap] = ancestor;
            ancestor = ancestor < 0 ? ancestor - 1 : parents[ancestor];
        }
    }
    check(tree_spec_validate(tree), "branched MIX1 test tree");
    engine.reset_state();
    check(engine.prefill_tokens(prompt, pred, err), err);
    check(MixE2eAccess::verify_tree(engine, tree, err), err);
    std::array<std::array<float, 2>, 8> tentative;
    for (int n = 0; n < tree.n_nodes; ++n) tentative[n] = MixE2eAccess::logits(engine, n);
    for (int n = 0; n < tree.n_nodes; ++n) {
        std::vector<int32_t> path_ids;
        for (int ancestor = n; ancestor >= 0; ancestor = parents[ancestor])
            path_ids.push_back(tree.tokens[ancestor]);
        engine.reset_state();
        check(engine.prefill_tokens(prompt, pred, err), err);
        for (const auto id : path_ids | std::views::reverse) check(engine.forward_token(id, pred, err), err);
        const auto serial_logits = MixE2eAccess::logits(engine);
        check(std::memcmp(tentative[n].data(), serial_logits.data(), sizeof(serial_logits)) == 0,
              "branched tree logits differ from serial replay at node " + std::to_string(n) +
              ": tree bits " + std::to_string(std::bit_cast<uint32_t>(tentative[n][0])) + "/" +
              std::to_string(std::bit_cast<uint32_t>(tentative[n][1])) + ", decode bits " +
              std::to_string(std::bit_cast<uint32_t>(serial_logits[0])) + "/" +
              std::to_string(std::bit_cast<uint32_t>(serial_logits[1])));
    }
    std::cout << "Branched tree bitwise parity 8/8\n";

    auto greedy = [&](bool batched) {
        engine.reset_state();
        int32_t next = -1;
        if (batched) {
            check(engine.prefill_tokens(prompt, next, err), err);
        } else {
            for (int32_t id : prompt) check(engine.forward_token(id, next, err), err);
        }
        std::vector<int32_t> result;
        for (int i = 0; i < 256; ++i) {
            result.push_back(next);
            check(engine.forward_token(next, next, err), err);
        }
        return result;
    };
    const auto serial = greedy(false);
    check(greedy(true) == serial, "256 greedy IDs after batched versus serial prefill");
    check(greedy(true) == serial, "256 greedy IDs repeated");
    auto forced_greedy = serial;
    forced_greedy.push_back(0); // metrics compares the logits after each of the 256 inputs
    for (const bool tree_mode : {false, true}) {
        UkaEngine::TeacherForcedMetrics metrics;
        check(engine.teacher_forced_metrics(prompt, forced_greedy, tree_mode, 4, 256, metrics, err), err);
        check(metrics.rows == 256 && metrics.top1_agree == 256 && metrics.bitwise_equal_rows == 256,
              "256 greedy tokens: serial/Verify logit parity");
    }
    std::cout << "Greedy parity 256/256\n";

    engine.reset_state();
    std::vector<int32_t> long_prompt(3840);
    for (size_t i = 0; i < long_prompt.size(); ++i) long_prompt[i] = scramble(i + 1500) % 2;
    MixE2eAccess::check_ple_batch(engine, long_prompt);
    check(engine.prefill_tokens(long_prompt, pred, err), err);
    for (int i = 0; i < 256; ++i) check(engine.forward_token(pred, pred, err), err);
    check(engine.cur_pos() == 4096 && !engine.forward_token(pred, pred, err), "4K context bound");
    std::cout << "4K context 3840 prefill + 256 decode\n";

#ifdef UKA_TEST_NATIVE_SHIM
    if (!std::getenv("UKA_NO_GRAPH")) {
        setenv("UKA_MIX_SINGLE_IB", "1", 1);
        check(engine.load(path, 512, 0, err, false, false, {}, {}, ple.path), err);
        MixE2eAccess::check_fixed_graph(engine);
        MixE2eAccess::check_filter_rebuild(engine);
        check(engine.load(path, 1024, 0, err, false, false, {}, {}, ple.path), err);
        MixE2eAccess::check_fixed_graph(engine);
        unsetenv("UKA_MIX_SINGLE_IB");
    }
#endif
    check(engine.load(path, 512, 0, err), err);
    check(engine.prefill_tokens(prompt, pred, err), err);
    check(engine.forward_token(pred, pred, err), err);
    const auto no_ple = MixE2eAccess::logits(engine);
    MixE2eAccess::check_filter_rebuild(engine);
    check(std::isfinite(no_ple[0]) && std::isfinite(no_ple[1]), "MIX1 without external PLE");
#ifdef UKA_TEST_NATIVE_SHIM
    check_native_errors(engine, path);
#endif
    // Keep the approximate route isolated from the exact tests above.
    unsetenv("UKA_MIX_PF_WMMA");
    unsetenv("UKA_INT8_WMMA_PREFILL");
    check(engine.load(path, 4096, 0, err, false, false, {}, {}, ple.path), err);
    engine.set_sampling(SamplingParams{.temperature = 0.0f, .seed = 42});
    long_prompt.resize(4096);
    MixE2eAccess::check_bundle(engine, long_prompt);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
