// DFly2 host draft-forward — CPU unit test (uka-dfly2-forward-test).
//
//   1. end-to-end: synthetic checkpoint dir -> Dfly2Loader::load ->
//      dfly2_draft_forward -> draft tokens emitted
//   2. oracle parity: an independent forward implementation (mirroring
//      scripts/dfly2_student_proto.py) reproduces out.logits elementwise
//   3. determinism: identical inputs -> identical outputs
//   4. sparse-index / anchor edge cases: no future context leaks past the
//      anchor, tile dedup/order invariance, empty context, causal vs
//      bidirectional block mask
//   5. optional-group plumbing: mtp fusion / tap fusion / hidden correction
//      actually change the result when their inputs are live
//   6. negative: missing paired-context views rejected

#include "uka/dfly2_loader.hpp"
#include "uka/dfly2_qsa.hpp"
#include "uka/dfly2_draft.hpp"
#ifdef DFLY2_GPU_FIXTURE
#include "uka/dfly2_gpu.hpp"
#endif
#include "uka/dfly2_export.hpp"   // dfly2_f32_to_f16 / dfly2_f16_to_f32

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_fails = 0;

void check(bool ok, const char* name) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
}

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint32_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return uint32_t(s >> 33); }
};

struct StwTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

int dtype_elem_size(const std::string& dt) { return (dt == "F16" || dt == "BF16") ? 2 : 4; }

uint16_t f32_to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t lsb = (x >> 16) & 1u;
    return uint16_t((x + 0x7FFFu + lsb) >> 16);
}

StwTensor make_tensor(Lcg& g, const std::string& name, const std::string& dtype,
                      std::vector<int64_t> shape) {
    StwTensor t;
    t.name = name;
    t.dtype = dtype;
    t.shape = shape;
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    const int esz = dtype_elem_size(dtype);
    t.data.resize(size_t(n) * size_t(esz));
    for (int64_t i = 0; i < n; ++i) {
        const float v = float(int(g.next() % 33) - 16) / 8.0f;
        if (dtype == "F16") {
            const uint16_t b = uka::dfly2_f32_to_f16(v);
            std::memcpy(t.data.data() + i * 2, &b, 2);
        } else if (dtype == "BF16") {
            const uint16_t b = f32_to_bf16(v);
            std::memcpy(t.data.data() + i * 2, &b, 2);
        } else {
            std::memcpy(t.data.data() + i * 4, &v, 4);
        }
    }
    return t;
}

bool write_safetensors(const std::string& path, const std::vector<StwTensor>& ts) {
    size_t off = 0;
    std::string json = "{";
    for (size_t i = 0; i < ts.size(); ++i) {
        const StwTensor& t = ts[i];
        if (i) json += ",";
        json += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t j = 0; j < t.shape.size(); ++j) {
            if (j) json += ",";
            json += std::to_string(t.shape[j]);
        }
        json += "],\"data_offsets\":[" + std::to_string(off) + "," +
                std::to_string(off + t.data.size()) + "]}";
        off += t.data.size();
    }
    json += "}";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint64_t hdr = json.size();
    std::fwrite(&hdr, 8, 1, f);
    std::fwrite(json.data(), 1, json.size(), f);
    for (const auto& t : ts) {
        if (!t.data.empty()) std::fwrite(t.data.data(), 1, t.data.size(), f);
    }
    std::fclose(f);
    return true;
}

bool mkdirs(const std::string& d) {
    std::error_code ec;
    return std::filesystem::create_directories(d, ec) || std::filesystem::exists(d, ec);
}

// Minimal .npy v1.0 writer (C-order, little-endian) for the proto-parity
// fixture — scripts/dfly2_parity_check.py consumes these with np.load.
bool write_npy(const std::string& path, const char* descr,
               const std::vector<int64_t>& shape, const void* data, size_t bytes) {
    std::string dict = "{'descr': '";
    dict += descr;
    dict += "', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) dict += ", ";
        dict += std::to_string(shape[i]);
    }
    if (shape.size() == 1) dict += ",";
    dict += "), }";
    // header: magic(6) + ver(2) + hlen(2) + dict, padded to 64-byte multiple
    size_t total = 10 + dict.size() + 1;
    const size_t pad = (64 - total % 64) % 64;
    dict += std::string(pad, ' ');
    dict += '\n';
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
    const uint16_t hlen = uint16_t(dict.size());
    bool ok = std::fwrite(magic, 1, 8, f) == 8 &&
              std::fwrite(&hlen, 2, 1, f) == 1 &&
              std::fwrite(dict.data(), 1, dict.size(), f) == dict.size() &&
              (bytes == 0 || std::fwrite(data, 1, bytes, f) == bytes);
    std::fclose(f);
    return ok;
}

bool write_npy_f32(const std::string& path, const std::vector<float>& v,
                   const std::vector<int64_t>& shape) {
    return write_npy(path, "<f4", shape, v.data(), v.size() * sizeof(float));
}
bool write_npy_i32(const std::string& path, const std::vector<int32_t>& v,
                   const std::vector<int64_t>& shape) {
    return write_npy(path, "<i4", shape, v.data(), v.size() * sizeof(int32_t));
}
bool write_npy_u8(const std::string& path, const std::vector<uint8_t>& v,
                  const std::vector<int64_t>& shape) {
    return write_npy(path, "|u1", shape, v.data(), v.size());
}

// Tiny forward geometry: 2 student layers, 2 paired layers, B=4 (anchor+3).
uka::Dfly2Config test_cfg() {
    uka::Dfly2Config c{};
    c.n_layers = 2;
    c.hidden_size = 32;
    c.inter_size = 48;
    c.n_q_heads = 4;
    c.n_kv_heads = 2;
#ifdef DFLY2_GPU_FIXTURE
    c.head_dim = 32;
#else
    c.head_dim = 8;
#endif
    //                  // gated q_proj rows = 4*2*8 = 64
    c.gated_attention = true;
    c.rope_dim = 4;                  // pairs (0,2) (1,3)
    c.rope_theta = 10000.0f;
    c.vocab_size = 64;
    c.mask_token_id = 60;
    c.block_size = 4;
    c.n_paired_layers = 2;
    c.paired_layers[0] = 15;
    c.paired_layers[1] = 31;
    c.tile_size = 4;
    return c;
}

// All optional groups the draft forward consumes (no selector/conf head —
// the forward does not read them).
std::vector<StwTensor> base_tensors(Lcg& g, const uka::Dfly2Config& c, bool full) {
    std::vector<StwTensor> ts;
    const int64_t H = c.hidden_size, I = c.inter_size, hd = c.head_dim;
    const int64_t qo = c.q_out_dim(), ko = c.kv_out_dim(), qi = c.attn_in_dim();
    for (int i = 0; i < c.n_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        ts.push_back(make_tensor(g, p + "input_layernorm.weight", "F32", {H}));
        ts.push_back(make_tensor(g, p + "post_attention_layernorm.weight", "F16", {H}));
        ts.push_back(make_tensor(g, p + "self_attn.q_proj.weight", "BF16", {qo, H}));
        ts.push_back(make_tensor(g, p + "self_attn.k_proj.weight", "F16", {ko, H}));
        ts.push_back(make_tensor(g, p + "self_attn.v_proj.weight", "F16", {ko, H}));
        ts.push_back(make_tensor(g, p + "self_attn.o_proj.weight", "F16", {H, qi}));
        ts.push_back(make_tensor(g, p + "self_attn.q_norm.weight", "F32", {hd}));
        ts.push_back(make_tensor(g, p + "self_attn.k_norm.weight", "F32", {hd}));
        ts.push_back(make_tensor(g, p + "mlp.gate_proj.weight", "BF16", {I, H}));
        ts.push_back(make_tensor(g, p + "mlp.up_proj.weight", "F16", {I, H}));
        ts.push_back(make_tensor(g, p + "mlp.down_proj.weight", "BF16", {H, I}));
    }
    ts.push_back(make_tensor(g, "norm.weight", "F32", {H}));
    if (full) {
        ts.push_back(make_tensor(g, "fc.weight", "BF16", {H, 5 * H}));
        ts.push_back(make_tensor(g, "hidden_norm.weight", "F32", {H}));
        ts.push_back(make_tensor(g, "mtp_fusion.eh_proj.weight", "BF16", {H, 2 * H}));
        ts.push_back(make_tensor(g, "mtp_fusion.e_norm.weight", "F32", {H}));
        ts.push_back(make_tensor(g, "mtp_fusion.h_norm.weight", "F32", {H}));
        ts.push_back(make_tensor(g, "hidden_correction.gate_proj.weight", "BF16", {H, 2 * H}));
        ts.push_back(make_tensor(g, "hidden_correction.up_proj.weight", "BF16", {H, 2 * H}));
        ts.push_back(make_tensor(g, "hidden_correction.down_proj.weight", "BF16", {H, H}));
        ts.push_back(make_tensor(g, "hidden_correction.h_norm.weight", "F32", {H}));
        ts.push_back(make_tensor(g, "hidden_correction.e_norm.weight", "F32", {H}));
    }
    ts.push_back(make_tensor(g, "token_embd.weight", "BF16", {int64_t(c.vocab_size), H}));
    return ts;
}

// ---------------------------------------------------------------------------
// Independent oracle forward (mirrors scripts/dfly2_student_proto.py)
// ---------------------------------------------------------------------------

std::vector<float> t_row(const uka::Dfly2Tensor& t, int64_t r) {
    const int64_t K = t.shape.back();
    auto out = std::vector<float>(size_t(K));
    for (int64_t k = 0; k < K; ++k) out[size_t(k)] = t.f32_at(r * K + k);
    return out;
}

std::vector<float> o_matvec(const uka::Dfly2Tensor& w, const std::vector<float>& x) {
    const int64_t N = w.shape[0], K = w.shape[1];
    std::vector<float> y(size_t(N), 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        float a = 0.0f;
        for (int64_t k = 0; k < K; ++k) a += w.f32_at(n * K + k) * x[size_t(k)];
        y[size_t(n)] = a;
    }
    return y;
}

std::vector<float> o_rmsn(const std::vector<float>& x, const uka::Dfly2Tensor& g, float eps) {
    std::vector<float> y(x.size());
    float ss = 0.0f;
    for (float v : x) ss += v * v;
    const float inv = 1.0f / std::sqrt(ss / float(x.size()) + eps);
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * g.f32_at(int64_t(i));
    return y;
}

void o_rope(std::vector<float>& v, int n_rot, int pos, float theta) {
    const int half = n_rot >> 1;
    for (int i = 0; i < half; ++i) {
        const float fr = std::pow(theta, -2.0f * float(i) / float(n_rot));
        const float ang = float(pos) * fr;
        const float s = std::sin(ang), c = std::cos(ang);
        const float x0 = v[size_t(i)], x1 = v[size_t(i + half)];
        v[size_t(i)]        = x0 * c - x1 * s;
        v[size_t(i + half)] = x0 * s + x1 * c;
    }
}

float o_sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float o_silu(float x) { return x * o_sig(x); }

void o_add(std::vector<float>& a, const std::vector<float>& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
}

std::vector<float> o_cat(const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<float> c = a;
    c.insert(c.end(), b.begin(), b.end());
    return c;
}

// Oracle logits [B-1, vocab] for one draft block (same contract as
// dfly2_draft_forward with keep_logits=true).
std::vector<float> oracle_forward(const uka::Dfly2Checkpoint& ck,
                                  const uka::Dfly2DraftContext& ctx,
                                  const uka::Dfly2DraftInput& in,
                                  bool causal, int tile_size_oracle) {
    const uka::Dfly2Config& c = ck.cfg;
    const int B = c.block_size;
    const int64_t H = c.hidden_size, I = c.inter_size, hd = c.head_dim;
    const int n_q = c.n_q_heads, n_kv = c.n_kv_heads;
    const float eps = c.rms_eps;

    auto h = std::vector<std::vector<float>>(size_t(B));
    for (int r = 0; r < B; ++r) {
        const int64_t tok = (r == 0) ? int64_t(in.anchor_token) : int64_t(c.mask_token_id);
        h[size_t(r)] = t_row(*ck.token_embd, tok);
    }
    if (c.has_tap_fusion) {
        std::vector<float> taps(5 * size_t(H), 0.0f);
        if (in.taps) std::memcpy(taps.data(), in.taps, 5 * size_t(H) * sizeof(float));
        auto f = o_rmsn(o_matvec(*ck.fc, taps), *ck.hidden_norm, eps);
        for (int r = 0; r < B; ++r) o_add(h[size_t(r)], f);
    }
    if (c.has_mtp_fusion && in.anchor_hidden) {
        std::vector<float> ah(in.anchor_hidden, in.anchor_hidden + H);
        auto f = o_matvec(*ck.eh_proj,
                          o_cat(o_rmsn(h[0], *ck.eh_e_norm, eps), o_rmsn(ah, *ck.eh_h_norm, eps)));
        o_add(h[0], f);
    }

    for (int li = 0; li < c.n_layers; ++li) {
        const uka::Dfly2LayerRef& lw = ck.layers[size_t(li)];
        const uka::Dfly2QsaKvView& kv = ctx.kv[li];
        uka::Dfly2SparseIndex sel = ctx.index[li];
        sel.anchor_pos = std::min(sel.anchor_pos, in.anchor_pos);
        sel.tile_size = tile_size_oracle;
        std::vector<int32_t> pos;
        int n_ctx = 0;
        if ((sel.n_tiles > 0 || sel.local_tiles > 0) && kv.len > 0) {
            const int cap = (sel.n_tiles + sel.local_tiles) * sel.tile_size;
            pos.resize(size_t(cap));
            n_ctx = uka::dfly2_expand_sparse_positions(sel, kv.len, pos.data(), int(pos.size()));
        }
        const int64_t hs = kv.head_stride ? kv.head_stride : int64_t(kv.len) * hd;
        const int64_t ss = kv.seq_stride ? kv.seq_stride : hd;

        auto xn = std::vector<std::vector<float>>(size_t(B));
        auto blk_k = std::vector<std::vector<float>>(size_t(B));
        auto blk_v = std::vector<std::vector<float>>(size_t(B));
        auto qf = std::vector<std::vector<float>>(size_t(B));
        for (int r = 0; r < B; ++r) {
            xn[size_t(r)] = o_rmsn(h[size_t(r)], *lw.input_norm, eps);
            qf[size_t(r)] = o_matvec(*lw.q_proj, xn[size_t(r)]);
            blk_k[size_t(r)] = o_matvec(*lw.k_proj, xn[size_t(r)]);
            blk_v[size_t(r)] = o_matvec(*lw.v_proj, xn[size_t(r)]);
        }
        for (int r = 0; r < B; ++r) {
            const int p = in.anchor_pos + r;
            for (int hh = 0; hh < n_q; ++hh) {
                std::vector<float> q(qf[size_t(r)].begin() + hh * 2 * hd,
                                     qf[size_t(r)].begin() + hh * 2 * hd + hd);
                q = o_rmsn(q, *lw.q_norm, eps);
                o_rope(q, c.rope_dim, p, c.rope_theta);
                std::copy(q.begin(), q.end(), qf[size_t(r)].begin() + hh * 2 * hd);
            }
            for (int hh = 0; hh < n_kv; ++hh) {
                std::vector<float> k(blk_k[size_t(r)].begin() + hh * hd,
                                     blk_k[size_t(r)].begin() + hh * hd + hd);
                k = o_rmsn(k, *lw.k_norm, eps);
                o_rope(k, c.rope_dim, p, c.rope_theta);
                std::copy(k.begin(), k.end(), blk_k[size_t(r)].begin() + hh * hd);
            }
        }

        const float scale = 1.0f / std::sqrt(float(hd));
        const int group = n_q / n_kv;
        for (int r = 0; r < B; ++r) {
            auto ao = std::vector<float>(size_t(n_q) * size_t(hd));
            for (int hh = 0; hh < n_q; ++hh) {
                const int kvh = hh / group;
                const float* q = qf[size_t(r)].data() + size_t(hh) * 2 * hd;
                const float* g = q + hd;
                const int blk_hi = causal ? r : B - 1;
                const int ns = n_ctx + blk_hi + 1;
                auto sc = std::vector<float>(size_t(ns));
                auto wgt = std::vector<float>(size_t(ns));
                int n = 0;
                for (int i = 0; i < n_ctx; ++i) {
                    const uint16_t* kp = kv.k + int64_t(kvh) * hs + int64_t(pos[size_t(i)]) * ss;
                    float s = 0.0f;
                    for (int64_t d = 0; d < hd; ++d) s += q[d] * uka::dfly2_f16_to_f32(kp[d]);
                    sc[size_t(n++)] = s * scale;
                }
                for (int j = 0; j <= blk_hi; ++j) {
                    const float* kp = blk_k[size_t(j)].data() + size_t(kvh) * hd;
                    float s = 0.0f;
                    for (int64_t d = 0; d < hd; ++d) s += q[d] * kp[d];
                    sc[size_t(n++)] = s * scale;
                }
                float m = -1e30f;
                for (int i = 0; i < ns; ++i) m = std::max(m, sc[size_t(i)]);
                float den = 0.0f;
                for (int i = 0; i < ns; ++i) {
                    wgt[size_t(i)] = std::exp(sc[size_t(i)] - m);
                    den += wgt[size_t(i)];
                }
                int i = 0;
                for (; i < n_ctx; ++i) {
                    const float w = wgt[size_t(i)] / den;
                    const uint16_t* vp = kv.v + int64_t(kvh) * hs + int64_t(pos[size_t(i)]) * ss;
                    for (int64_t d = 0; d < hd; ++d)
                        ao[size_t(hh) * hd + d] += w * uka::dfly2_f16_to_f32(vp[d]);
                }
                for (int j = 0; j <= blk_hi; ++j, ++i) {
                    const float w = wgt[size_t(i)] / den;
                    const float* vp = blk_v[size_t(j)].data() + size_t(kvh) * hd;
                    for (int64_t d = 0; d < hd; ++d) ao[size_t(hh) * hd + d] += w * vp[d];
                }
                for (int64_t d = 0; d < hd; ++d) ao[size_t(hh) * hd + d] *= o_sig(g[d]);
            }
            o_add(h[size_t(r)], o_matvec(*lw.o_proj, ao));
            auto x2 = o_rmsn(h[size_t(r)], *lw.post_attn_norm, eps);
            auto gg = o_matvec(*lw.gate_proj, x2);
            auto uu = o_matvec(*lw.up_proj, x2);
            for (int64_t d = 0; d < I; ++d) uu[size_t(d)] = o_silu(gg[size_t(d)]) * uu[size_t(d)];
            o_add(h[size_t(r)], o_matvec(*lw.down_proj, uu));
        }
    }

    auto hn = std::vector<std::vector<float>>(size_t(B));
    for (int r = 0; r < B; ++r) hn[size_t(r)] = o_rmsn(h[size_t(r)], *ck.final_norm, eps);
    if (c.has_hidden_correction) {
        for (int r = 0; r < B; ++r) {
            std::vector<float> ep(size_t(H), 0.0f);
            if (r > 0) {
                const int64_t tok = (r == 1) ? int64_t(in.anchor_token) : int64_t(c.mask_token_id);
                ep = t_row(*ck.token_embd, tok);
            }
            auto cat = o_cat(o_rmsn(hn[size_t(r)], *ck.corr_h_norm, eps),
                             o_rmsn(ep, *ck.corr_e_norm, eps));
            auto gg = o_matvec(*ck.corr_gate, cat);
            auto uu = o_matvec(*ck.corr_up, cat);
            for (int64_t d = 0; d < H; ++d) uu[size_t(d)] = o_silu(gg[size_t(d)]) * uu[size_t(d)];
            o_add(hn[size_t(r)], o_matvec(*ck.corr_down, uu));
        }
    }

    std::vector<float> logits(size_t(B - 1) * size_t(c.vocab_size));
    for (int r = 1; r < B; ++r) {
        auto lg = o_matvec(*ck.lm_head, hn[size_t(r)]);
        std::copy(lg.begin(), lg.end(), logits.begin() + size_t(r - 1) * c.vocab_size);
    }
    return logits;
}

// ---------------------------------------------------------------------------
// Context fixture
// ---------------------------------------------------------------------------

struct Ctx {
    std::vector<uint16_t> k[2];   // [pair] [n_kv*len*hd]
    std::vector<uint16_t> v[2];
    uka::Dfly2QsaKvView kv[2];
    uka::Dfly2SparseIndex idx[2];
    std::vector<int32_t> tiles[2];
    uka::Dfly2DraftContext dctx;
    int len = 0;
};

Ctx make_ctx(const uka::Dfly2Config& c, int len, int anchor_pos, uint64_t seed) {
    Ctx x;
    x.len = len;
    const int n_kv = c.n_kv_heads, hd = c.head_dim;
    Lcg g(seed);
    for (int p = 0; p < 2; ++p) {
        x.k[p].resize(size_t(n_kv) * size_t(len) * size_t(hd));
        x.v[p].resize(size_t(n_kv) * size_t(len) * size_t(hd));
        for (size_t i = 0; i < x.k[p].size(); ++i) {
            x.k[p][i] = uka::dfly2_f32_to_f16(float(int(g.next() % 33) - 16) / 8.0f);
            x.v[p][i] = uka::dfly2_f32_to_f16(float(int(g.next() % 33) - 16) / 8.0f);
        }
        x.kv[p].k = x.k[p].data();
        x.kv[p].v = x.v[p].data();
        x.kv[p].n_kv = n_kv;
        x.kv[p].hd = hd;
        x.kv[p].head_stride = int64_t(len) * hd;
        x.kv[p].seq_stride = hd;
        x.kv[p].len = len;
        const int nt = (len + c.tile_size - 1) / c.tile_size;
        x.tiles[p].resize(size_t(nt));
        for (int t = 0; t < nt; ++t) x.tiles[p][size_t(t)] = t;
        x.idx[p].tile_ids = x.tiles[p].data();
        x.idx[p].n_tiles = nt;
        x.idx[p].tile_size = c.tile_size;
        x.idx[p].anchor_pos = anchor_pos;
    }
    x.dctx.kv = x.kv;
    x.dctx.index = x.idx;
    x.dctx.n_pairs = 2;
    return x;
}

// Elementwise compare: |a-b| <= rtol * max(1, |b|). fp32 matvec accumulation
// order differs between the two implementations, so exact-equality is not
// expected — structural bugs (missing fusion, wrong row layout, leakage)
// produce errors orders of magnitude above this bound.
bool close_vec(const std::vector<float>& a, const std::vector<float>& b, float rtol) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!(std::fabs(a[i] - b[i]) <= rtol * std::max(1.0f, std::fabs(b[i])))) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

bool load_ckpt(const std::string& dir, const uka::Dfly2Config& c, uka::Dfly2Checkpoint& ck) {
    std::string err;
    if (!uka::Dfly2Loader::load(dir, ck, err, c)) {
        std::printf("  load failed: %s\n", err.c_str());
        return false;
    }
    return ck.loaded;
}

bool write_ckpt(const std::string& dir, const uka::Dfly2Config& c, uint64_t seed, bool full) {
    Lcg g(seed);
    auto ts = base_tensors(g, c, full);
    return mkdirs(dir) && write_safetensors(dir + "/model.safetensors", ts);
}

// End-to-end + oracle parity + determinism.
bool test_oracle(const std::string& dir) {
    const uka::Dfly2Config c = test_cfg();
    if (!write_ckpt(dir, c, 100, true)) return false;
    uka::Dfly2Checkpoint ck;
    if (!load_ckpt(dir, c, ck)) return false;

    const int anchor_pos = 7;
    Ctx x = make_ctx(c, 20, anchor_pos, 200);
    auto ah = std::vector<float>(size_t(c.hidden_size));
    auto taps = std::vector<float>(5 * size_t(c.hidden_size));
    Lcg g(300);
    for (auto& v : ah)   v = float(int(g.next() % 33) - 16) / 8.0f;
    for (auto& v : taps) v = float(int(g.next() % 33) - 16) / 8.0f;

    uka::Dfly2DraftInput in{};
    in.anchor_token = 3;
    in.anchor_pos = anchor_pos;
    in.anchor_hidden = ah.data();
    in.taps = taps.data();

    uka::Dfly2DraftOutput o1, o2;
    std::string err;
    if (!uka::dfly2_draft_forward(ck, x.dctx, in, o1, err, true) ||
        !uka::dfly2_draft_forward(ck, x.dctx, in, o2, err, true)) {
        std::printf("  forward failed: %s\n", err.c_str());
        return false;
    }
    bool ok = true;
    ok &= o1.n_slots == c.block_size - 1 && int(o1.tokens.size()) == c.block_size - 1;
    ok &= o1.logits == o2.logits && o1.tokens == o2.tokens;   // determinism
    auto want = oracle_forward(ck, x.dctx, in, true, c.tile_size);
    ok &= close_vec(o1.logits, want, 1e-4f);
    if (!ok) {
        for (size_t i = 0; i < o1.logits.size(); ++i)
            if (std::fabs(o1.logits[i] - want[i]) > 1e-4f * std::max(1.0f, std::fabs(want[i])))
                std::printf("  logits[%zu]: got %.6f want %.6f\n", i, o1.logits[i], want[i]);
    }
    // Position 19 and 4096 both see all 20 cache rows, so their logits
    // must differ from rotation alone. The long-position case allows
    // 2e-4 for end-to-end FP32 drift between the two forward implementations.
    std::vector<float> last_cache_position_logits;
    for (int pos : {0, 19, 4096}) {
        in.anchor_pos = pos;
        for (auto& index : x.idx) index.anchor_pos = pos;
        uka::Dfly2DraftOutput shifted;
        if (!uka::dfly2_draft_forward(ck, x.dctx, in, shifted, err, true)) {
            std::printf("  forward at position %d failed: %s\n", pos, err.c_str());
            return false;
        }
        const auto expected = oracle_forward(ck, x.dctx, in, true, c.tile_size);
        const float tolerance = pos == 4096 ? 2e-4f : 1e-4f;
        if (!close_vec(shifted.logits, expected, tolerance)) {
            std::printf("  logits disagree with RoPE oracle at position %d\n", pos);
            ok = false;
        }
        if (pos == 19) last_cache_position_logits = shifted.logits;
        if (pos == 4096 && close_vec(shifted.logits, last_cache_position_logits, tolerance)) {
            std::puts("  changing only the RoPE position must change the logits");
            ok = false;
        }
    }
    for (int t : o1.tokens) ok &= t >= 0 && t < c.vocab_size;
    for (float p : o1.top1_prob) ok &= p > 0.0f && p <= 1.0f;
    return ok;
}

// Optional-group plumbing: live fusion inputs must actually change logits.
bool test_group_inputs(const std::string& dir) {
    const uka::Dfly2Config c = test_cfg();
    if (!write_ckpt(dir, c, 101, true)) return false;
    uka::Dfly2Checkpoint ck;
    if (!load_ckpt(dir, c, ck)) return false;

    Ctx x = make_ctx(c, 20, 7, 201);
    std::vector<float> ah(size_t(c.hidden_size), 0.25f);
    std::vector<float> taps(5 * size_t(c.hidden_size), 0.5f);
    uka::Dfly2DraftInput base{};
    base.anchor_token = 5;
    base.anchor_pos = 7;
    uka::Dfly2DraftInput rich = base;
    rich.anchor_hidden = ah.data();
    rich.taps = taps.data();

    uka::Dfly2DraftOutput ob, orr;
    std::string err;
    if (!uka::dfly2_draft_forward(ck, x.dctx, base, ob, err, true) ||
        !uka::dfly2_draft_forward(ck, x.dctx, rich, orr, err, true)) return false;
    // Baseline (no mtp input, taps implicit-zero) vs live inputs must differ.
    bool diff = !close_vec(ob.logits, orr.logits, 1e-6f);

    // A checkpoint without the optional groups must still forward cleanly.
    const std::string d2 = dir + "_plain";
    if (!write_ckpt(d2, c, 102, false)) return false;
    uka::Dfly2Checkpoint ck2;
    if (!load_ckpt(d2, c, ck2)) return false;
    uka::Dfly2DraftOutput op;
    if (!uka::dfly2_draft_forward(ck2, x.dctx, base, op, err, true)) return false;
    // ...and its logits must differ from the full checkpoint's (the groups do
    // contribute; accidental no-op wiring would make them identical).
    diff &= !close_vec(ob.logits, op.logits, 1e-6f);
    return diff;
}

// Anchor cap: context rows beyond anchor_pos must never influence the block.
bool test_anchor_cap(const std::string& dir) {
    const uka::Dfly2Config c = test_cfg();
    if (!write_ckpt(dir, c, 103, true)) return false;
    uka::Dfly2Checkpoint ck;
    if (!load_ckpt(dir, c, ck)) return false;

    const int anchor_pos = 7;
    Ctx x = make_ctx(c, 20, anchor_pos, 203);
    uka::Dfly2DraftInput in{};
    in.anchor_token = 9;
    in.anchor_pos = anchor_pos;
    uka::Dfly2DraftOutput ref;
    std::string err;
    if (!uka::dfly2_draft_forward(ck, x.dctx, in, ref, err, true)) return false;

    // Corrupt every context row > anchor_pos in BOTH pairs: if any leaked
    // past the anchor cap the logits would move.
    const int hd = c.head_dim, n_kv = c.n_kv_heads;
    for (int p = 0; p < 2; ++p) {
        for (int hh = 0; hh < n_kv; ++hh) {
            for (int r = anchor_pos + 1; r < x.len; ++r) {
                for (int d = 0; d < hd; ++d) {
                    x.k[p][size_t(hh) * size_t(x.len) * hd + size_t(r) * hd + d] =
                        uka::dfly2_f32_to_f16(7.5f);
                    x.v[p][size_t(hh) * size_t(x.len) * hd + size_t(r) * hd + d] =
                        uka::dfly2_f32_to_f16(-9.0f);
                }
            }
        }
    }
    uka::Dfly2DraftOutput mut;
    if (!uka::dfly2_draft_forward(ck, x.dctx, in, mut, err, true)) return false;
    // Mutations may reorder accumulation (reversed sparse order), so allow
    // a small relative tolerance; a real context leak moves logits far more.
    return close_vec(ref.logits, mut.logits, 1e-4f) && ref.tokens == mut.tokens;
}

// Sparse-index semantics: tile dedup + order invariance; shuffled/extra-dup
// selection gives identical context.
bool test_index_semantics(const std::string& dir) {
    const uka::Dfly2Config c = test_cfg();
    if (!write_ckpt(dir, c, 104, true)) return false;
    uka::Dfly2Checkpoint ck;
    if (!load_ckpt(dir, c, ck)) return false;

    Ctx x = make_ctx(c, 20, 9, 204);
    uka::Dfly2DraftInput in{};
    in.anchor_token = 11;
    in.anchor_pos = 9;

    int32_t t0[] = {3, 0, 2, 0, 1, -2, 3};   // dup + negative + out of order
    int32_t t1[] = {0, 1, 2, 3};
    bool ok = true;
    for (int p = 0; p < 2; ++p) {
        x.idx[p].tile_ids = t0;
        x.idx[p].n_tiles = 7;
    }
    uka::Dfly2DraftOutput a;
    std::string err;
    ok &= uka::dfly2_draft_forward(ck, x.dctx, in, a, err, true);
    for (int p = 0; p < 2; ++p) {
        x.idx[p].tile_ids = t1;
        x.idx[p].n_tiles = 4;
    }
    uka::Dfly2DraftOutput b;
    ok &= uka::dfly2_draft_forward(ck, x.dctx, in, b, err, true);
    ok &= close_vec(a.logits, b.logits, 0.0f);

    // Causal vs bidirectional must differ somewhere when the block has
    // multiple rows (slot 0 sees only row 0 under causal).
    ck.cfg.causal_block_mask = false;
    uka::Dfly2DraftOutput bi;
    ok &= uka::dfly2_draft_forward(ck, x.dctx, in, bi, err, true);
    ok &= !close_vec(a.logits, bi.logits, 1e-6f);
    ck.cfg.causal_block_mask = true;

    // Anchor moved earlier -> different legal context -> different output.
    uka::Dfly2DraftInput early = in;
    early.anchor_pos = 3;
    for (int p = 0; p < 2; ++p) x.idx[p].anchor_pos = 3;
    uka::Dfly2DraftOutput e;
    ok &= uka::dfly2_draft_forward(ck, x.dctx, early, e, err, true);
    ok &= !close_vec(a.logits, e.logits, 1e-6f);
    return ok;
}

// Empty-context + empty-selection edge cases; negatives rejected.
bool test_edges(const std::string& dir) {
    const uka::Dfly2Config c = test_cfg();
    if (!write_ckpt(dir, c, 105, true)) return false;
    uka::Dfly2Checkpoint ck;
    if (!load_ckpt(dir, c, ck)) return false;

    bool ok = true;
    // kv_len = 0, no tiles: block-only attention still produces a block.
    Ctx x = make_ctx(c, 1, 0, 205);          // allocate, then zero the len
    for (int p = 0; p < 2; ++p) {
        x.kv[p].len = 0;
        x.idx[p].n_tiles = 0;
    }
    uka::Dfly2DraftInput in{};
    in.anchor_token = 1;
    in.anchor_pos = 0;
    uka::Dfly2DraftOutput a, b;
    std::string err;
    ok &= uka::dfly2_draft_forward(ck, x.dctx, in, a, err, true);
    ok &= uka::dfly2_draft_forward(ck, x.dctx, in, b, err, true);
    ok &= a.n_slots == c.block_size - 1 && a.logits == b.logits;

    // Missing paired views -> hard failure.
    uka::Dfly2DraftContext none{};
    none.n_pairs = 0;
    uka::Dfly2DraftOutput z;
    ok &= !uka::dfly2_draft_forward(ck, none, in, z, err);

    // Bad anchor token -> rejected.
    uka::Dfly2DraftInput bad = in;
    bad.anchor_token = c.vocab_size + 5;
    ok &= !uka::dfly2_draft_forward(ck, x.dctx, bad, z, err);

    // Anchor token swap must change the block (row-0 embedding feeds the model).
    uka::Dfly2DraftInput alt = in;
    alt.anchor_token = 2;
    ok &= uka::dfly2_draft_forward(ck, x.dctx, alt, b, err, true);
    ok &= !close_vec(a.logits, b.logits, 1e-6f);
    return ok;
}

// ---------------------------------------------------------------------------
// Proto-parity fixture dump (--dump <dir>)
// ---------------------------------------------------------------------------
// Writes the checkpoint (model.safetensors), every forward input (block ids/
// positions, per-layer committed KV + visibility mask, anchor hidden, taps)
// and the host forward's reference logits as .npy + meta.json. The numpy
// twin of scripts/dfly2_student_proto.py in scripts/dfly2_parity_check.py
// must reproduce logits.npy within tolerance — the done criterion for the
// draft-forward work.
bool dump_parity_fixture(const std::string& dir, bool int8_fixture = false) {
    uka::Dfly2Config c = test_cfg();
    if (int8_fixture) c.head_dim = 32;
    c.local_tiles = 2;                 // exercise the forced local window union
    if (!mkdirs(dir) || !write_ckpt(dir, c, 77, true)) return false;
    uka::Dfly2Checkpoint ck;
    if (!load_ckpt(dir, c, ck)) return false;

    const int len = 20, anchor_pos = 15;
    Ctx x = make_ctx(c, len, anchor_pos, 88);
    // Exercise the export contract: int8 values times FP16 per-32 scales,
    // rounded to FP16 before either reference or GPU consumes them.
    if (int8_fixture) {
        if (c.head_dim % 32) return false;
        for (int p = 0; p < 2; ++p) for (auto* values : {&x.k[p], &x.v[p]}) {
            for (size_t i = 0; i < values->size(); ++i) {
                int8_t q = int8_t(int((i * 17 + p * 13) % 255) - 127);
                uint16_t scale = uka::dfly2_f32_to_f16(float(1 + (i / 32) % 7) / 128.0f);
                (*values)[i] = uka::dfly2_f32_to_f16(float(q) * uka::dfly2_f16_to_f32(scale));
            }
        }
    }
    // Per-layer sparse selections that genuinely differ from the local
    // window: layer 0 picks tiles {0,3} (pos 0-3,12-15), layer 1 tile {1}
    // (pos 4-7). Local window adds pos 8..15 to both.
    const int32_t sel0[] = {0, 3}, sel1[] = {1};
    x.idx[0].tile_ids = sel0; x.idx[0].n_tiles = 2;
    x.idx[1].tile_ids = sel1; x.idx[1].n_tiles = 1;
    x.idx[0].local_tiles = c.local_tiles;
    x.idx[1].local_tiles = c.local_tiles;

    auto ah = std::vector<float>(size_t(c.hidden_size));
    auto taps = std::vector<float>(5 * size_t(c.hidden_size));
    Lcg g(99);
    for (auto& v : ah)   v = float(int(g.next() % 33) - 16) / 8.0f;
    for (auto& v : taps) v = float(int(g.next() % 33) - 16) / 8.0f;

    uka::Dfly2DraftInput in{};
    in.anchor_token = 3;
    in.anchor_pos = anchor_pos;
    in.anchor_hidden = ah.data();
    in.taps = taps.data();

    uka::Dfly2DraftOutput out;
    std::string err;
    if (!uka::dfly2_draft_forward(ck, x.dctx, in, out, err, true)) {
        std::printf("  forward failed: %s\n", err.c_str());
        return false;
    }

#ifdef DFLY2_GPU_FIXTURE
    uka::Dfly2GpuState gs{};
    if (!uka::dfly2_gpu_stage(ck, gs, err)) { std::printf("GPU stage: %s\n", err.c_str()); return false; }
    uka::Dfly2GpuPairCtx gc[2]{};
    std::vector<void*> device;
    auto upload = [&](const void* src, size_t bytes) -> void* {
        void* dst = nullptr;
        if (hipMalloc(&dst, bytes) != hipSuccess) return nullptr;
        device.push_back(dst);
        if (hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice) != hipSuccess) return nullptr;
        return dst;
    };
    bool gpu_ok = true;
    if (int8_fixture) {
        std::vector<uint16_t> packed;
        for (int p = 0; p < 2; ++p) {
            packed.insert(packed.end(), x.k[p].begin(), x.k[p].end());
            packed.insert(packed.end(), x.v[p].begin(), x.v[p].end());
        }
        gpu_ok = uka::dfly2_gpu_stage_kv(gs, packed.data(), packed.size(), err);
    }
    for (int p = 0; p < 2; ++p) {
        std::vector<int32_t> positions(size_t(len), 0);
        int n = uka::dfly2_expand_sparse_positions(x.idx[p], len, positions.data(), len);
        gc[p].k = int8_fixture ? gs.staged_kv + size_t(p * 2) * x.k[p].size() : static_cast<__half*>(upload(x.k[p].data(), x.k[p].size()*sizeof(uint16_t)));
        gc[p].v = int8_fixture ? gs.staged_kv + size_t(p * 2 + 1) * x.v[p].size() : static_cast<__half*>(upload(x.v[p].data(), x.v[p].size()*sizeof(uint16_t)));
        gc[p].pos = static_cast<int32_t*>(upload(positions.data(), size_t(n)*sizeof(int32_t)));
        gc[p].n_pos = n; gc[p].len = len;
        gc[p].head_stride = int64_t(len)*c.head_dim; gc[p].seq_stride = c.head_dim;
        gpu_ok &= n > 0 && gc[p].k && gc[p].v && gc[p].pos;
    }
    auto* dah = static_cast<float*>(upload(ah.data(), ah.size()*sizeof(float)));
    auto* dtaps = static_cast<float*>(upload(taps.data(), taps.size()*sizeof(float)));
    std::vector<int32_t> toks; std::vector<float> probs, gpu_logits;
    gpu_ok = gpu_ok && dah && dtaps && uka::dfly2_gpu_forward(gs, ck.cfg, gc, 2, in.anchor_token,
        in.anchor_pos, dah, dtaps, toks, probs, err, nullptr, &gpu_logits);
    if (gpu_ok) gpu_ok = write_npy_f32(dir + "/gpu_logits.npy", gpu_logits, {c.block_size - 1, c.vocab_size});
    for (void* ptr : device) hipFree(ptr);
    uka::dfly2_gpu_release(gs);
    if (!gpu_ok) { std::printf("GPU fixture failed: %s\n", err.c_str()); return false; }
#endif
    // Expanded per-layer ctx visibility over the committed rows 0..len-1
    // (positions > anchor exist in the arrays, masked out like a real cache).
    std::vector<uint8_t> mask[2];
    for (int p = 0; p < 2; ++p) {
        mask[p].assign(size_t(len), 0);
        const int cap = (x.idx[p].n_tiles + x.idx[p].local_tiles) * c.tile_size;
        auto pos = std::vector<int32_t>(size_t(cap));
        const int np = uka::dfly2_expand_sparse_positions(x.idx[p], len, pos.data(), cap);
        if (np < 0) return false;
        for (int i = 0; i < np; ++i) mask[p][size_t(pos[size_t(i)])] = 1;
    }
    const int64_t H = c.hidden_size, n_kv = c.n_kv_heads, hd = c.head_dim;
    bool ok = true;
    for (int p = 0; p < 2; ++p) {
        auto kf = std::vector<float>(x.k[p].size());
        auto vf = std::vector<float>(x.v[p].size());
        for (size_t i = 0; i < kf.size(); ++i) kf[i] = uka::dfly2_f16_to_f32(x.k[p][i]);
        for (size_t i = 0; i < vf.size(); ++i) vf[i] = uka::dfly2_f16_to_f32(x.v[p][i]);
        const std::string pp = dir + "/ctx" + std::to_string(p) + "_";
        ok &= write_npy_f32(pp + "k.npy", kf, {n_kv, len, hd});
        ok &= write_npy_f32(pp + "v.npy", vf, {n_kv, len, hd});
        ok &= write_npy_u8(pp + "mask.npy", mask[p], {len});
    }
    std::vector<int32_t> ids(size_t(c.block_size), int32_t(c.mask_token_id));
    ids[0] = in.anchor_token;
    std::vector<int32_t> poss(size_t(c.block_size));
    for (int r = 0; r < c.block_size; ++r) poss[size_t(r)] = anchor_pos + r;
    ok &= write_npy_i32(dir + "/input_ids.npy", ids, {c.block_size});
    ok &= write_npy_i32(dir + "/positions.npy", poss, {c.block_size});
    ok &= write_npy_f32(dir + "/anchor_hidden.npy", ah, {H});
    ok &= write_npy_f32(dir + "/taps.npy", taps, {5, H});
    ok &= write_npy_f32(dir + "/logits.npy", out.logits, {c.block_size - 1, c.vocab_size});

    char meta[1024];
    std::snprintf(meta, sizeof(meta),
        "{\n"
        "  \"hidden_size\": %d, \"inter_size\": %d, \"num_layers\": %d,\n"
        "  \"num_q_heads\": %d, \"num_kv_heads\": %d, \"head_dim\": %d,\n"
        "  \"rope_dim\": %d, \"rope_theta\": %.9g, \"rms_eps\": %.9g,\n"
        "  \"vocab_size\": %d, \"mask_token_id\": %d, \"block_rows\": %d,\n"
        "  \"n_pairs\": %d, \"tile_size\": %d, \"local_tiles\": %d,\n"
        "  \"block_mode\": \"%s\", \"gated_attention\": true,\n"
        "  \"use_tap_fc\": true, \"use_mtp_fusion\": true,\n"
        "  \"use_hidden_correction\": true, \"anchor_pos\": %d\n"
        "}\n",
        c.hidden_size, c.inter_size, c.n_layers, c.n_q_heads, c.n_kv_heads,
        c.head_dim, c.rope_dim, double(c.rope_theta), double(c.rms_eps),
        c.vocab_size, c.mask_token_id, c.block_size, x.dctx.n_pairs,
        c.tile_size, c.local_tiles, c.causal_block_mask ? "causal" : "bidirectional",
        anchor_pos);
    FILE* f = std::fopen((dir + "/meta.json").c_str(), "wb");
    ok &= f && std::fwrite(meta, 1, std::strlen(meta), f) == std::strlen(meta);
    if (f) std::fclose(f);
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && (std::string(argv[1]) == "--dump" || std::string(argv[1]) == "--dump-int8")) {
        if (!dump_parity_fixture(argv[2], std::string(argv[1]) == "--dump-int8")) {
            std::printf("FAILED: parity fixture dump\n");
            return 1;
        }
        std::printf("parity fixture written to %s\n", argv[2]);
        return 0;
    }
    const std::string root = "dfly2_forward_test_out";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);

    check(test_oracle(root + "/oracle"),
          "e2e: load -> forward -> drafts; oracle logits parity; determinism");
    check(test_group_inputs(root + "/groups"),
          "optional groups: mtp/tap/correction inputs change the result");
    check(test_anchor_cap(root + "/anchor"),
          "anchor cap: context rows > anchor_pos never leak into the block");
    check(test_index_semantics(root + "/index"),
          "sparse index: dedup/order invariance, causal vs bidir, anchor move");
    check(test_edges(root + "/edges"),
          "edges: empty context, missing views + bad anchor rejected, anchor swap");

    if (g_fails) {
        std::printf("\nFAILED: %d/%d checks\n", g_fails, g_checks);
        return 1;
    }
    std::printf("\nALL PASS (%d checks)\n", g_checks);
    return 0;
}
