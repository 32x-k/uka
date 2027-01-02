#include "pclq.hpp"
#include "frame.hpp"
#include "dispatch.hpp"
#include "pclq_z2.hpp"
#include <array>
#include <openssl/sha.h>

namespace uka::glimmer::gpu {
namespace {
struct Projection {
    DensePolicy policy;
    Action op;
    Uploaded weights;
    shared_ptr<Input> scratch;
    bool compact = false, wave = false;
    bool residuals;
    Projection(DensePolicy p, Action a, const Blob &b, shared_ptr<Input> s)
        : policy(p), op(std::move(a)), weights(b, false), scratch(std::move(s)),
          residuals(b.v[14] <= 26 || b.at(Blob::Side)[26] != 0) {}
};

template <int B> Action select_action(const DensePolicy &policy, const vector<U> &h, bool dense) {
    if (dense) {
        auto pick = policy.core<B>(true);
        const Shape8 shape{int(h[21]), int(h[22]), int(h[23])};
        // The two wave32 GPUs use different preferred INT8 layouts. Reuse the
        // layout recorded by the packer for parity, without retuning timings.
        if (shape != pick.shape)
            pick = DensePolicy(!policy.rdna4, h[2], h[3]).core<B>(true);
        require(h[1] == Dense8 && shape == pick.shape, "unknown dense control layout");
        return dense_action("dense", 0, pick.run);
    }
    require(h[1] == Combined && h[7] == 7, "expected Hybrid7");
    // Match Schedule::hybrid cold (the whole model exceeds L2).
    if (policy.large) {
        if constexpr (B == 64) {
            if (policy.rdna4)
                return hy_action<B, 7, 8, 3, 1, 0, 0>("hybrid", 0);
            return hy_action<B, 7, 8, 5, 1, 0, 0>("hybrid", 0);
        } else {
            if (policy.rdna4)
                return hy_action<B, 7, 8, 3, 1, 0, 1>("hybrid", 0);
            return hy_action<B, 7, 12, 5, 1, 0, 1>("hybrid", 0);
        }
    }
    if (policy.rdna4)
        return hy_action<B, 7, 8, 5, 1, 0, 0>("hybrid", 0);
    return hy_action<B, 7, 8, 3, 1, 0, 0>("hybrid", 0);
}

__global__ void to_half(const float *x, _Float16 *out, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k)
        out[i] = static_cast<_Float16>(x[i]);
}

string digest(const vector<U> &words) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char *>(words.data()), words.size() * 4, hash);
    ostringstream out;
    for (auto byte : hash)
        out << hex << setw(2) << setfill('0') << int(byte);
    return out.str();
}
} // namespace

#include "pclq_prefill.hpp"
#include "pclq_verify.hpp"
#include "pclq_wide.hpp"
struct Pclq {
    unique_ptr<Batch> batch;
    vector<unique_ptr<Projection>> layers;
};

#include "pclq_activation.hpp"
#include "pclq_group.hpp"

// Repack once on upload and release the old Polar payload. The directory
// is a deterministic prefix sum over Wave32 masks, independent of scheduling.
template <int Block>
size_t upload_zp4(Projection &p, Batch &batch, const Blob &source) {
    auto &v = p.weights.view;
    auto &storage = p.weights.data;
    const U tiles = p.scratch->tiles, groups = tiles * 256;
    const U side = source.v[9], body = groups * 8, dir = groups / 16;
    auto *temp = reinterpret_cast<U *>(batch.partial.p);
    require(!v.m && dir <= batch.partial.n, "unexpected Z2 layout");
    wave_z2::expand<Block, false><<<tiles, 256>>>(v.row(), reinterpret_cast<Quad *>(batch.w.p));
    H(hipMemsetAsync(temp, 0, dir * sizeof(U), hipStreamPerThread));
    zp4::encode<Block, false><<<tiles, 256>>>(batch.w.p, temp, nullptr, nullptr);
    H(hipGetLastError());
    vector<U> index(dir);
    H(hipMemcpy(index.data(), temp, dir * sizeof(U), hipMemcpyDeviceToHost));
    U patches = 1;
    for (U j = 0; j < dir; j += 2) {
        index[j + 1] = patches;
        patches += popcount(index[j]);
    }
    size_t words = (size_t(side) + body + dir + patches * 16 + 63) & ~size_t(63);
    require(words * 32 < size_t(groups) * 64 * 5, "ZP4 exceeds 5 bpw");
    Dev<U> packed(words);
    U *w = packed.p + side, *m = w + body, *e = m + dir;
    H(hipMemcpy(packed.p, storage.p, side * sizeof(U), hipMemcpyDeviceToDevice));
    H(hipMemcpy(m, index.data(), dir * sizeof(U), hipMemcpyHostToDevice));
    H(hipMemsetAsync(e, 0, 64, hipStreamPerThread));
    zp4::encode<Block, true><<<tiles, 256>>>(batch.w.p, m, w, e);
    H(hipGetLastError());
    H(hipStreamSynchronize(hipStreamPerThread));
    swap(storage.p, packed.p);
    swap(storage.n, packed.n);
    v.h = storage.p + source.v[8];
    v.w = w;
    v.m = m;
    v.e = e;
    v.d = v.l = nullptr;
    v.mask = v.per = 0;
    return words * sizeof(U);
}

shared_ptr<Pclq> load_pclq(const string &path, bool dense, size_t &bytes, string &error) try {
    auto model = make_shared<Pclq>();
    string marker;
    require(bool(ifstream(fs::path(path) / "ready") >> marker) &&
                (marker == "UKA-HY7-1" || marker == "UKA-Z2-1"),
            "incomplete PCLQ cache");
    const bool compact = marker == "UKA-Z2-1" && !dense;
    const char *requested = std::getenv("UKA_GLIMMER_ZP4");
    const bool use_zp4 = requested && string_view(requested) == "1";
    require(!use_zp4 || compact, "ZP4 requires a Z2 cache");
    if (!dense)
        model->batch = make_unique<Batch>();
    const fs::path root(path);
    hipDeviceProp_t props{};
    int id;
    H(hipGetDevice(&id));
    H(hipGetDeviceProperties(&props, id));
    string arch(props.gcnArchName);
    require(arch.starts_with("gfx1201") || arch.starts_with("gfx1151"), "PCLQ GPU");
    ifstream sums(root / "checksums");
    map<tuple<int, int, int>, shared_ptr<Input>> buffers;
    constexpr int rows[] = {4096, 256, 256, 4096, 6656, 19968, 19968, 6656};
    constexpr int cols[] = {6656, 6656, 6656, 6656, 4096, 6656, 6656, 19968};
    for (int i = 0; i < 416; ++i) {
        string hy, hn, di, dn;
        sums >> hy >> hn >> di >> dn;
        require(sums && hn == to_string(i) + ".hy7" && dn == to_string(i) + ".i8",
                "cache manifest");
        if (marker == "UKA-Z2-1") {
            sums >> hy >> hn;
            require(sums && hn == to_string(i) + ".z2", "Z2 manifest");
        }
        auto file = root / (dense ? dn : hn);
        int n = rows[i % 8], k = cols[i % 8], b = n == 19968 ? 64 : 128;
        require(fs::file_size(file) < size_t(n) * k * 2, "cache size");
        auto data = readfile<U>(file);
        require(data.size() >= 64 && digest(data) == (dense ? di : hy), "cache digest");
        require(data[2] == U(n) && data[3] == U(k) && data[4] == U(b), "cache dimensions");
        auto &input = buffers[{n, k, b}];
        if (!input)
            input = make_shared<Input>(vector<_Float16>(k), n, k, b);
        DensePolicy policy(arch.starts_with("gfx1201"), n, k);
        Action action = b == 64 ? select_action<64>(policy, data, dense)
                                : select_action<128>(policy, data, dense);
        Blob blob(std::move(data));
        blob.validate();
        require(dense || blob.fits(), "Hybrid7 cache must use less than 5 bpw");
        require((blob.v[29] == z2::magic) == compact, "projection codec");
        bool wave = false;
        if (compact) {
            z2::validate(blob);
            if (blob.v[5] && blob.at(Blob::Side)[26] == 0)
                wave = b == 64 ? wave_z2::prepare<64>(blob, *model->batch)
                               : wave_z2::prepare<128>(blob, *model->batch);
            action = b == 64 ? z2::action<64>(0) : z2::action<128>(0);
        }
        if (!compact && !dense && policy.rdna4 && blob.v[5]) {
            if (b == 64 && prepare_rank<64>(blob, *model->batch))
                action = rank_optimized<64, 32, 7, 8, 1, 1>("rank", 0);
            if (b == 128 && prepare_rank<128>(blob, *model->batch))
                action = rank_optimized<128, 32, 7, 8, 1, 1>("rank", 0);
        }
        require(dense || blob.fits(), "device projection must use less than 5 bpw");
        require(!use_zp4 || (policy.rdna4 && wave), "ZP4 requires Wave32 Z2 on gfx1201");
        if (!use_zp4)
            bytes += blob.bytes();
        model->layers.push_back(make_unique<Projection>(policy, std::move(action), blob, input));
        model->layers.back()->compact = compact;
        if (wave) {
            auto &p = *model->layers.back();
            p.wave = true;
            if (b == 64)
                wave_z2::finish<64>(p, *model->batch, blob.v[30]);
            else
                wave_z2::finish<128>(p, *model->batch, blob.v[30]);
            if (use_zp4)
                bytes += b == 64 ? upload_zp4<64>(p, *model->batch, blob)
                                 : upload_zp4<128>(p, *model->batch, blob);
        }
        if (blob.v[1] == Rank) {
            if (b == 64)
                finish_rank<64>(*model->layers.back(), *model->batch);
            else
                finish_rank<128>(*model->layers.back(), *model->batch);
        }
    }
    if (use_zp4)
        cout << "ZP4 resident projections 416 bytes=" << bytes << endl;
    if (compact && !use_zp4)
        require(bytes * 8 < 3ull * 25163726848ull, "Z2 resident budget exceeded");
    return model;
} catch (const exception &e) {
    error = e.what();
    return {};
}

void project(Pclq &model, int index, const float *x, float *y, int count) {
    auto &p = *model.layers.at(index);
    auto &s = *p.scratch;
    if (use_wide_wmma(p, count)) {
        if (count == 8)
            verify_wide<8>(*model.batch, p, x, y);
        else
            verify_wide<16>(*model.batch, p, x, y);
        return;
    }
    if (model.batch && (count == 2 || count == 4 || count == 8) && p.weights.view.half) {
        auto run = [&]<int Rows>() {
            if (s.b == 64)
                verify_project<64, Rows>(*model.batch, p, x, y);
            else
                verify_project<128, Rows>(*model.batch, p, x, y);
        };
        if (count == 2)
            run.operator()<2>();
        else if (count == 4)
            run.operator()<4>();
        else
            run.operator()<8>();
        return;
    }
    if (model.batch && count >= 16 && count <= Batch::limit && p.weights.view.half) {
        if (s.b == 64)
            prefill<64>(*model.batch, p, x, y, count);
        else
            prefill<128>(*model.batch, p, x, y, count);
        return;
    }
    if (p.wave || p.weights.view.codec == Rank) {
        for (int t = 0; t < count; ++t)
            project_rank(p, x + t * s.k, y + t * s.n);
        return;
    }
    for (int t = 0; t < count; ++t) {
        to_half<<<(s.k + 255) / 256, 256>>>(x + t * s.k, s.x.p, s.k);
        p.op.run(p.policy, p.weights.view, s, true, false, nullptr);
        H(hipMemcpyAsync(y + t * s.n, s.y.p, s.n * sizeof(float), hipMemcpyDeviceToDevice,
                         hipStreamPerThread));
    }
}
} // namespace uka::glimmer::gpu

namespace uka::glimmer::gpu {
__global__ void compare_words(const U *a, const U *b, int n, int *mismatch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && a[i] != b[i])
        atomicExch(mismatch, 1);
}

// Invert the paired weight layout for an independent comparison
// with the canonical signed bytes recovered from the Hybrid7 file.
template <int B> __global__ void audit_unpair(const Quad *in, Quad *out) {
    const int g = blockIdx.x * 256 + threadIdx.x;
    constexpr int parts = B / 64, span = 16384 / B;
    const int channel = threadIdx.x / parts, side = g % parts;
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int offset = blockIdx.x * 1024 + (side * 4 + pair * 2) * span + channel;
        Quad a = in[offset], b = in[offset + span];
        out[g * 4 + pair * 2] = Quad{a[0], a[1], b[0], b[1]};
        out[g * 4 + pair * 2 + 1] = Quad{a[2], a[3], b[2], b[3]};
    }
}

__global__ void audit_activation(const float *x, const float *other, float *gated, bool down) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (down)
        gated[i] = (x[i] / (1.0f + expf(-x[i]))) * other[i];
    else
        gated[i] = x[i] * (1.0f / (1.0f + expf(-other[i])));
}

void audit_rows(Pclq &model, const string &path, int rows, bool z2_reference) {
    mt19937 rng(20270101);
    vector<float> x(rows * Batch::width);
    for (auto &value : x)
        value = uniform_real_distribution<float>(-2, 2)(rng);
    // Include a product just below a half-way value which rounds to
    // the midpoint in FP32. Direct FP16 rounding gives a different bit.
    constexpr float tie = 1.0f + 3.0f / 2048.0f + 0x1p-23f;
    x[0] = tie;
    x[1] = 16.0f;
    for (int count : {1, 4}) {
        x[count * 4096] = 16.0f;
        x[count * 19968 + 1] = tie / 16.0f;
    }
    Dev<float> gated(x.size());
    Dev<float> input(x), result(x.size()), reference(x.size()), traced(x.size());
    for (auto &value : x)
        value = uniform_real_distribution<float>(-4, 4)(rng);
    Dev<float> other_rows(x);
    Dev<signed char> recovered(Batch::width * 6656), unpaired(Batch::width * 6656);
    Dev<int> partial(rows * 19968 * 104), mismatch(vector<int>{0});
    Dev<int> wide_partial(16 * 19968 * 104);
    auto compare = [&](const void *a, const void *b, int size) {
        compare_words<<<(size + 255) / 256, 256>>>((const U *)a, (const U *)b, size, mismatch.p);
    };
    auto &batch = *model.batch;
    cout << "Z2 wave projections " << count_if(model.layers.begin(), model.layers.end(),
        [](const auto &p) { return p->wave; }) << endl;
    for (int i = 0; i < 416; ++i) {
        auto &p = *model.layers.at(i);
        auto &s = *p.scratch;
        auto &v = p.weights.view;
        require(v.half, "unexpected side representation");
        // A grouped launch must match each standalone fused projection,
        // including the quantizer state and every integer block.
        auto check_group = [&]<int Block, int Rows>() {
            constexpr int count = Block == 64 ? 2 : 4;
            constexpr int stride = Batch::width * Rows;
            auto outputs = [&](float *ptr) {
                return std::array<float *, 4>{ptr, ptr + stride, ptr + 2 * stride, ptr + 3 * stride};
            };
            if (!try_group<Block, false, Rows>(model, i, input.p, outputs(result.p)))
                return;
            require(try_group<Block, true, Rows>(model, i, input.p, outputs(traced.p)), "group trace");
            for (int j = 0; j < count; ++j) {
                auto &member = *model.layers.at(i + j);
                auto &buf = *member.scratch;
                for (int t = 0; t < Rows; ++t) {
                    const int qrow = j * Rows + t;
                    const int offset = j * stride + t * buf.n;
                    project_rank<true>(member, input.p + t * buf.k, reference.p);
                    compare(buf.q.p, batch.q.p + qrow * buf.k, buf.k / 4);
                    compare(buf.sc.p, batch.sc.p + qrow * buf.nb, buf.nb);
                    compare(buf.z.p, batch.partial.p + offset * buf.nb, buf.n * buf.nb);
                    compare(traced.p + offset, reference.p, buf.n);
                    compare(result.p + offset, reference.p, buf.n);
                }
            }
        };
        if (i % 8 == 0) {
            check_group.operator()<128, 1>();
            check_group.operator()<128, 4>();
        }
        if (i % 8 == 5) {
            check_group.operator()<64, 1>();
            check_group.operator()<64, 4>();
        }
        // Compare the transformed layout to the original disk decoder when
        // the deployment cache does not include the larger Hybrid7 files.
        const auto suffix = z2_reference ? ".z2" : ".hy7";
        Blob original(readfile<U>(fs::path(path) / (to_string(i) + suffix)));
        original.validate();
        auto op = s.b == 64 ? select_action<64>(p.policy, original.v, false)
                            : select_action<128>(p.policy, original.v, false);
        if (z2_reference) {
            require(p.wave, "Z2 reference requires a transformed projection");
            z2::validate(original);
            op = s.b == 64 ? z2::action<64>(0) : z2::action<128>(0);
        }
        Uploaded source(original, true);
        project(model, i, input.p, result.p, rows);
        auto trace = [&]<int B>() {
            launch_batch<B, true>(batch, p, traced.p, rows, partial.p);
        };
        if (s.b == 64)
            trace.operator()<64>();
        else
            trace.operator()<128>();
        auto *canonical = batch.w.p;
        if (paired_prefill(p, rows)) {
            auto invert = [&]<int B>() {
                audit_unpair<B><<<s.tiles, 256>>>(reinterpret_cast<const Quad *>(batch.w.p),
                                                   reinterpret_cast<Quad *>(unpaired.p));
            };
            if (s.b == 128)
                invert.operator()<128>();
            else
                invert.operator()<64>();
            canonical = unpaired.p;
        }
        compare(result.p, traced.p, rows * s.n);
        for (int t = 0; t < rows; ++t) {
            project(model, i, input.p + t * s.k, reference.p + t * s.n, 1);
            compare(s.q.p, batch.q.p + t * s.k, s.k / 4);
            compare(s.sc.p, batch.sc.p + t * s.nb, s.nb);
            if (p.wave || v.codec == Rank) {
                project_rank<true>(p, input.p + t * s.k, traced.p + t * s.n);
                compare(s.z.p, partial.p + t * s.n * s.nb, s.n * s.nb);
                compare(traced.p + t * s.n, reference.p + t * s.n, s.n);
            }
            to_half<<<(s.k + 255) / 256, 256>>>(input.p + t * s.k, s.x.p, s.k);
            op.run(p.policy, source.view, s, true, t == 0, recovered.p);
            if (t == 0)
                compare(canonical, recovered.p, s.n * s.k / 4);
            compare(s.y.p, reference.p + t * s.n, s.n);
            compare(s.z.p, partial.p + t * s.n * s.nb, s.n * s.nb);
            compare(s.q.p, batch.q.p + t * s.k, s.k / 4);
            compare(s.sc.p, batch.sc.p + t * s.nb, s.nb);
        }
        compare(result.p, reference.p, rows * s.n);
        // Compare the production verify path to the independently traced
        // single-row and WMMA results, including every integer scale block.
        auto check_wide = [&]<int Rows>() {
            if (!use_wide_wmma(p, Rows))
                return false;
            H(hipMemsetAsync(result.p, 0xff, Rows * s.n * sizeof(float), hipStreamPerThread));
            H(hipMemsetAsync(traced.p, 0xff, Rows * s.n * sizeof(float), hipStreamPerThread));
            H(hipMemsetAsync(wide_partial.p, 0x7f, Rows * s.n * s.nb * sizeof(int),
                             hipStreamPerThread));
            H(hipMemsetAsync(recovered.p, 0, s.n * s.k, hipStreamPerThread));
            project(model, i, input.p, result.p, Rows);
            verify_wide<Rows, true>(batch, p, input.p, traced.p, wide_partial.p, recovered.p);
            compare(result.p, reference.p, Rows * s.n);
            compare(traced.p, result.p, Rows * s.n);
            compare(wide_partial.p, partial.p, Rows * s.n * s.nb);
            compare(canonical, recovered.p, s.n * s.k / 4);
            return true;
        };
        auto check_verify = [&]<int Rows>() {
            H(hipMemsetAsync(result.p, 0xff, Rows * s.n * sizeof(float), hipStreamPerThread));
            H(hipMemsetAsync(batch.partial.p, 0x7f, Rows * s.n * s.nb * sizeof(int), hipStreamPerThread));
            project(model, i, input.p, result.p, Rows);
            compare(result.p, reference.p, Rows * s.n);
            H(hipMemsetAsync(recovered.p, 0, s.n * s.k, hipStreamPerThread));
            auto recover = [&]<int Block>() {
                if (Rows == 4 && (p.wave || v.codec == Rank)) {
                    H(hipMemsetAsync(traced.p, 0xff, Rows * s.n * sizeof(float), hipStreamPerThread));
                    launch_verify_fused<Block, true>(batch, p, traced.p, recovered.p);
                    compare(traced.p, result.p, Rows * s.n);
                } else {
                    compare(batch.partial.p, partial.p, Rows * s.n * s.nb);
                    launch_verify_dot<Block, Rows, true>(batch, p, recovered.p);
                }
            };
            if (s.b == 64)
                recover.template operator()<64>();
            else
                recover.template operator()<128>();
            compare(batch.partial.p, partial.p, Rows * s.n * s.nb);
            compare(canonical, recovered.p, s.n * s.k / 4);
        };
        check_verify.operator()<2>();
        check_verify.operator()<4>();
        if (!check_wide.operator()<8>())
            check_verify.operator()<8>();
        check_wide.operator()<16>();
        if ((p.wave || v.codec == Rank) && (i % 8 == 4 || i % 8 == 7)) {
            auto check_gate = [&]<int Rows>() {
                const float *other = Rows <= 4 ? input.p + Rows * s.k : other_rows.p;
                int *sums = Rows <= 4 ? batch.partial.p : wide_partial.p;
                audit_activation<<<Rows * s.k / 256, 256>>>(input.p, other, gated.p, p.policy.down);
                H(hipMemsetAsync(result.p, 0xff, Rows * s.n * sizeof(float), hipStreamPerThread));
                require(project_gated(model, i, input.p, other, result.p, Rows), "gated path");
                for (int t = 0; t < Rows; ++t) {
                    project_rank(p, gated.p + t * s.k, reference.p + t * s.n);
                    compare(s.q.p, batch.q.p + t * s.k, s.k / 4);
                    compare(s.sc.p, batch.sc.p + t * s.nb, s.nb);
                }
                compare(result.p, reference.p, Rows * s.n);
                H(hipMemsetAsync(traced.p, 0xff, Rows * s.n * sizeof(float), hipStreamPerThread));
                H(hipMemsetAsync(sums, 0x7f, Rows * s.n * s.nb * sizeof(int),
                                 hipStreamPerThread));
                if constexpr (Rows <= 4)
                    gated_rank<Rows, true>(batch, p, input.p, other, traced.p, recovered.p);
                else
                    verify_wide<Rows, true>(batch, p, input.p, traced.p, sums, recovered.p, other);
                for (int t = 0; t < Rows; ++t) {
                    project_rank<true>(p, gated.p + t * s.k, reference.p + t * s.n);
                    compare(s.z.p, sums + t * s.n * s.nb, s.n * s.nb);
                    compare(s.q.p, batch.q.p + t * s.k, s.k / 4);
                    compare(s.sc.p, batch.sc.p + t * s.nb, s.nb);
                }
                compare(traced.p, reference.p, Rows * s.n);
            };
            check_gate.operator()<1>();
            check_gate.operator()<4>();
            if (use_wide_wmma(p, 8))
                check_gate.operator()<8>();
            if (use_wide_wmma(p, 16))
                check_gate.operator()<16>();
            if (paired_prefill(p, rows)) {
                audit_activation<<<rows * s.k / 256, 256>>>(input.p, other_rows.p, gated.p,
                                                             p.policy.down);
                H(hipMemsetAsync(result.p, 0xff, rows * s.n * sizeof(float), hipStreamPerThread));
                require(project_gated(model, i, input.p, other_rows.p, result.p, rows),
                        "gated prefill");
                trace.operator()<128>();
                compare(result.p, traced.p, rows * s.n);
                for (int t = 0; t < rows; ++t) {
                    to_half<<<s.k / 256, 256>>>(gated.p + t * s.k, s.x.p, s.k);
                    op.run(p.policy, source.view, s, true, false, nullptr);
                    compare(s.q.p, batch.q.p + t * s.k, s.k / 4);
                    compare(s.sc.p, batch.sc.p + t * s.nb, s.nb);
                    compare(s.y.p, result.p + t * s.n, s.n);
                    compare(s.z.p, partial.p + t * s.n * s.nb, s.n * s.nb);
                }
            }
        }

        H(hipGetLastError());
        H(hipStreamSynchronize(hipStreamPerThread));
        mismatch.check({0}, "prefill/verify bit mismatch");
        if (i % 8 == 7)
            cout << "verified layer " << i / 8 << endl;
    }
}

void audit_prefill(Pclq &model, const string &path, bool z2_reference) {
    audit_rows(model, path, 17, z2_reference);
    audit_rows(model, path, 65, z2_reference);
}
} // namespace uka::glimmer::gpu
