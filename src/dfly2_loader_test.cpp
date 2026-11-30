// DFly2 Native Loader — CPU unit test (uka-dfly2-loader-test).
//
//   1. synthesizes safetensors checkpoints (8B header len + JSON + data) with
//      reduced dims and verifies header/shape/dtype round-trip + full
//      Dfly2Loader::load validation (all optional groups)
//   2. shared_head.safetensors resolution: untied (own lm_head), tied via
//      missing lm_head in both the model file and the shared-head file
//   3. negative checks: missing tensor / bad dtype / bad shape / no embed
//   4. QSA12 sparse-position expansion (anchor cap, dedup, overflow) and the
//      gated sparse-attention host reference vs a hand-computed expectation

#include "uka/dfly2_loader.hpp"
#include "uka/dfly2_qsa.hpp"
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
    std::string dtype;            // "F16" | "BF16" | "F32" | "I32"
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

int dtype_elem_size(const std::string& dt) {
    if (dt == "F16" || dt == "BF16") return 2;
    return 4;
}

uint16_t f32_to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t lsb = (x >> 16) & 1u;
    return uint16_t((x + 0x7FFFu + lsb) >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Deterministic payload: values in [-2, 2) exactly representable in bf16/fp16.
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
        const float v = float(int(g.next() % 33) - 16) / 8.0f;  // multiples of 1/8
        if (dtype == "F16") {
            const uint16_t b = uka::dfly2_f32_to_f16(v);
            std::memcpy(t.data.data() + i * 2, &b, 2);
        } else if (dtype == "BF16") {
            const uint16_t b = f32_to_bf16(v);
            std::memcpy(t.data.data() + i * 2, &b, 2);
        } else if (dtype == "F32") {
            std::memcpy(t.data.data() + i * 4, &v, 4);
        } else {
            const int32_t x = int32_t(g.next());
            std::memcpy(t.data.data() + i * 4, &x, 4);
        }
    }
    return t;
}

bool write_safetensors(const std::string& path, const std::vector<StwTensor>& ts) {
    // data_offsets are relative to the start of the byte buffer after the JSON.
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

// Reduced test geometry (real QSA12 dims are covered by the engine-side
// cross-check; the loader validates whatever Dfly2Config declares).
uka::Dfly2Config test_cfg() {
    uka::Dfly2Config c{};
    c.n_layers = 3;
    c.hidden_size = 64;
    c.inter_size = 96;
    c.n_q_heads = 4;
    c.n_kv_heads = 2;
    c.head_dim = 8;
    c.gated_attention = true;      // q_proj rows = 4 * 2 * 8 = 64
    c.vocab_size = 512;
    return c;
}

// Full optional-group tensor set for `n` layers at the test geometry.
std::vector<StwTensor> base_tensors(Lcg& g, const uka::Dfly2Config& c) {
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
    ts.push_back(make_tensor(g, "candidate_selector.hidden_projection.weight",
                             "BF16", {int64_t(c.selector_rank), H}));
    ts.push_back(make_tensor(g, "candidate_selector.predecessor_codebook",
                             "BF16", {int64_t(c.vocab_size), int64_t(c.selector_rank)}));
    ts.push_back(make_tensor(g, "candidate_selector.successor_codebook",
                             "BF16", {int64_t(c.vocab_size), int64_t(c.selector_rank)}));
    ts.push_back(make_tensor(g, "confidence_head.weight", "F16", {1, H}));
    return ts;
}

StwTensor embd_tensor(Lcg& g, const uka::Dfly2Config& c) {
    return make_tensor(g, "token_embd.weight", "BF16",
                       {int64_t(c.vocab_size), int64_t(c.hidden_size)});
}

StwTensor head_tensor(Lcg& g, const uka::Dfly2Config& c) {
    return make_tensor(g, "lm_head.weight", "BF16",
                       {int64_t(c.vocab_size), int64_t(c.hidden_size)});
}

bool mkdirs(const std::string& d) {
    std::error_code ec;
    return std::filesystem::create_directories(d, ec) || std::filesystem::exists(d, ec);
}

// ---- Case A: untied head in shared_head.safetensors, all optional groups ----
bool test_untied_shared_head(const std::string& dir) {
    const uka::Dfly2Config c = test_cfg();
    Lcg g(42);
    auto model_ts = base_tensors(g, c);          // no embd/lm_head in model file
    Lcg ge(7);
    std::vector<StwTensor> head_ts = {embd_tensor(ge, c), head_tensor(ge, c)};
    if (!mkdirs(dir) ||
        !write_safetensors(dir + "/model.safetensors", model_ts) ||
        !write_safetensors(dir + "/shared_head.safetensors", head_ts)) return false;

    uka::Dfly2Checkpoint ck;
    std::string err;
    if (!uka::Dfly2Loader::load(dir, ck, err, c)) {
        std::printf("  load failed: %s\n", err.c_str());
        return false;
    }
    bool ok = ck.loaded && !ck.cfg.tie_embeddings &&
              ck.cfg.has_tap_fusion && ck.cfg.has_mtp_fusion &&
              ck.cfg.has_hidden_correction && ck.cfg.has_candidate_selector &&
              ck.cfg.has_confidence_head;
    ok = ok && ck.token_embd && ck.lm_head && ck.lm_head != ck.token_embd;
    ok = ok && ck.shared_head.is_open() && int(ck.layers.size()) == c.n_layers;
    ok = ok && ck.token_embd->shape_is({c.vocab_size, c.hidden_size});

    // Byte-level round-trip on a few tensors (mmap data must equal the file
    // payload bit-for-bit, and f32_at must decode the encoded values).
    const StwTensor& src_emb = head_ts[0];
    const StwTensor& src_head = head_ts[1];
    ok = ok && ck.token_embd->nbytes == src_emb.data.size() &&
         std::memcmp(ck.token_embd->data, src_emb.data.data(), src_emb.data.size()) == 0;
    ok = ok && ck.lm_head->nbytes == src_head.data.size() &&
         std::memcmp(ck.lm_head->data, src_head.data.data(), src_head.data.size()) == 0;
    for (int64_t i = 0; i < 8; ++i) {
        uint16_t b;
        std::memcpy(&b, src_emb.data.data() + i * 2, 2);
        if (ck.token_embd->f32_at(i) != bf16_to_f32(b)) ok = false;
    }
    return ok;
}

// ---- Case B: tied head inside model.safetensors (no lm_head, no shared) ----
bool test_tied_in_model(const std::string& dir) {
    const uka::Dfly2Config c = test_cfg();
    Lcg g(43);
    auto ts = base_tensors(g, c);
    Lcg ge(8);
    ts.push_back(embd_tensor(ge, c));
    if (!mkdirs(dir) || !write_safetensors(dir + "/model.safetensors", ts)) return false;
    uka::Dfly2Checkpoint ck;
    std::string err;
    if (!uka::Dfly2Loader::load(dir, ck, err, c)) {
        std::printf("  load failed: %s\n", err.c_str());
        return false;
    }
    return ck.loaded && ck.cfg.tie_embeddings && ck.lm_head == ck.token_embd &&
           !ck.shared_head.is_open();
}

// ---- Case C: tied via shared_head that ships only token_embd ----
bool test_tied_shared_head(const std::string& dir) {
    const uka::Dfly2Config c = test_cfg();
    Lcg g(44);
    auto ts = base_tensors(g, c);
    Lcg ge(9);
    std::vector<StwTensor> head_ts = {embd_tensor(ge, c)};
    if (!mkdirs(dir) ||
        !write_safetensors(dir + "/model.safetensors", ts) ||
        !write_safetensors(dir + "/shared_head.safetensors", head_ts)) return false;
    uka::Dfly2Checkpoint ck;
    std::string err;
    if (!uka::Dfly2Loader::load(dir, ck, err, c)) {
        std::printf("  load failed: %s\n", err.c_str());
        return false;
    }
    return ck.loaded && ck.cfg.tie_embeddings && ck.lm_head == ck.token_embd &&
           ck.shared_head.is_open();
}

// ---- Case D: direct .safetensors file path (tied, output.weight alias) ----
bool test_direct_file(const std::string& dir) {
    const uka::Dfly2Config c = test_cfg();
    Lcg g(45);
    auto ts = base_tensors(g, c);
    Lcg ge(10);
    ts.push_back(embd_tensor(ge, c));
    StwTensor out = head_tensor(ge, c);
    out.name = "output.weight";                // untied via the output alias
    ts.push_back(out);
    const std::string file = dir + "/dfly2_drafter.safetensors";
    if (!mkdirs(dir) || !write_safetensors(file, ts)) return false;
    uka::Dfly2Checkpoint ck;
    std::string err;
    if (!uka::Dfly2Loader::load(file, ck, err, c)) {
        std::printf("  load failed: %s\n", err.c_str());
        return false;
    }
    return ck.loaded && !ck.cfg.tie_embeddings && ck.lm_head == ck.model.find("output.weight");
}

// ---- Negative cases: each must fail to load ----
bool test_negatives(const std::string& root) {
    const uka::Dfly2Config c = test_cfg();
    bool ok = true;
    auto expect_fail = [&](const std::string& dir,
                           const std::vector<StwTensor>& model_ts,
                           const std::vector<StwTensor>* head_ts,
                           const char* what) {
        if (!mkdirs(dir) || !write_safetensors(dir + "/model.safetensors", model_ts)) {
            std::printf("[FAIL] %s: fixture write\n", what);
            ok = false;
            return;
        }
        if (head_ts && !write_safetensors(dir + "/shared_head.safetensors", *head_ts)) {
            std::printf("[FAIL] %s: fixture write\n", what);
            ok = false;
            return;
        }
        uka::Dfly2Checkpoint ck;
        std::string err;
        if (uka::Dfly2Loader::load(dir, ck, err, c)) {
            std::printf("[FAIL] %s: load unexpectedly succeeded\n", what);
            ok = false;
        }
    };

    {   // missing required layer tensor
        Lcg g(46);
        auto ts = base_tensors(g, c);
        Lcg ge(11);
        ts.push_back(embd_tensor(ge, c));
        ts.erase(std::remove_if(ts.begin(), ts.end(), [](const StwTensor& t) {
            return t.name == "layers.1.self_attn.o_proj.weight";
        }), ts.end());
        expect_fail(root + "/bad_missing", ts, nullptr, "missing o_proj");
    }
    {   // wrong dtype on a weight matrix (F32 instead of F16/BF16)
        Lcg g(47);
        auto ts = base_tensors(g, c);
        Lcg ge(12);
        ts.push_back(embd_tensor(ge, c));
        for (auto& t : ts) {
            if (t.name == "layers.0.self_attn.q_proj.weight") {
                t = make_tensor(g, t.name, "F32", t.shape);
            }
        }
        expect_fail(root + "/bad_dtype", ts, nullptr, "F32 q_proj");
    }
    {   // wrong shape (k_proj off by one row)
        Lcg g(48);
        auto ts = base_tensors(g, c);
        Lcg ge(13);
        ts.push_back(embd_tensor(ge, c));
        for (auto& t : ts) {
            if (t.name == "layers.0.self_attn.k_proj.weight") {
                t = make_tensor(g, t.name, t.dtype, {15, t.shape[1]});
            }
        }
        expect_fail(root + "/bad_shape", ts, nullptr, "bad k_proj shape");
    }
    {   // no token_embd anywhere
        Lcg g(49);
        auto ts = base_tensors(g, c);
        expect_fail(root + "/bad_noembd", ts, nullptr, "missing token_embd");
    }
    {   // data_offsets past the end of the data region -> must reject
        const std::string p = root + "/bad_offsets/model.safetensors";
        if (mkdirs(root + "/bad_offsets")) {
            FILE* f = std::fopen(p.c_str(), "wb");
            if (f) {
                const std::string json =
                    "{\"norm.weight\":{\"dtype\":\"F32\",\"shape\":[64],"
                    "\"data_offsets\":[0,256]}}";
                const uint64_t hdr = json.size();
                std::fwrite(&hdr, 8, 1, f);
                std::fwrite(json.data(), 1, json.size(), f);
                const float z = 0.0f;
                std::fwrite(&z, 4, 1, f);           // only 4 bytes of data
                std::fclose(f);
            }
            uka::Dfly2Checkpoint ck;
            std::string err;
            if (uka::Dfly2Loader::load(root + "/bad_offsets", ck, err, c)) {
                std::printf("[FAIL] out-of-range data_offsets accepted\n");
                ok = false;
            }
        }
    }
    return ok;
}

// ---- QSA12 sparse-position expansion ----
bool test_expand() {
    bool ok = true;
    int32_t tiles[] = {2, 0, 2, 1, -3};
    uka::Dfly2SparseIndex sel{};
    sel.tile_ids = tiles;
    sel.n_tiles = 5;
    sel.tile_size = 4;
    sel.anchor_pos = 9;
    int32_t out[64];
    const int n = uka::dfly2_expand_sparse_positions(sel, 16, out, 64);
    // tiles {-3,0,1,2} -> tile0:0-3, tile1:4-7, tile2:8-11 capped at 9 => 0..9
    ok &= n == 10;
    for (int i = 0; i < 10 && ok; ++i) ok = out[i] == i;
    // anchor deeper than kv -> kv_len caps instead
    sel.anchor_pos = 100;
    ok &= uka::dfly2_expand_sparse_positions(sel, 6, out, 64) == 6;
    // anchor before the first tile -> empty
    sel.anchor_pos = 0;
    ok &= uka::dfly2_expand_sparse_positions(sel, 16, out, 64) == 1 && out[0] == 0;
    sel.anchor_pos = -1;
    ok &= uka::dfly2_expand_sparse_positions(sel, 16, out, 64) == 0;
    // overflow -> -1
    sel.anchor_pos = 9;
    ok &= uka::dfly2_expand_sparse_positions(sel, 16, out, 4) == -1;
    return ok;
}

// ---- QSA12 gated sparse attention host reference ----
uint16_t f16(float v) { return uka::dfly2_f32_to_f16(v); }

bool test_qsa_ref() {
    bool ok = true;
    const int B = 3, n_q = 2, n_kv = 1, hd = 2;

    // Committed KV: 1 kv head, 4 positions [n_kv=1][len=4][hd=2] fp16.
    uint16_t ck[8], cv[8];
    const float kvals[4][2] = {{1, 0}, {0, 1}, {1, 1}, {0, 0}};
    const float vvals[4][2] = {{10, 0}, {0, 10}, {1, 1}, {100, 100}};
    for (int p = 0; p < 4; ++p) {
        for (int d = 0; d < 2; ++d) {
            ck[p * 2 + d] = f16(kvals[p][d]);
            cv[p * 2 + d] = f16(vvals[p][d]);
        }
    }
    uka::Dfly2QsaKvView ctx{};
    ctx.k = ck; ctx.v = cv; ctx.n_kv = n_kv; ctx.hd = hd;
    ctx.head_stride = 4 * hd; ctx.seq_stride = hd; ctx.len = 4;

    // Anchor at pos 1: tile 0 (tile_size 4 covers pos 0..3) is truncated to
    // positions {0,1} by the anchor cap -> positions 2,3 must not leak in.
    int32_t tiles[] = {0};
    uka::Dfly2SparseIndex sel{};
    sel.tile_ids = tiles; sel.n_tiles = 1; sel.tile_size = 4; sel.anchor_pos = 1;

    // q_gated [B][n_q][2*hd]: head0 Q=[1,0] gate=[0,0] (sigmoid=0.5);
    // head1 Q=[0,1] gate=[20,-20] (sigmoid ~= {1,0}).
    float qg[B * n_q * 2 * hd];
    for (int r = 0; r < B; ++r) {
        for (int d = 0; d < hd; ++d) {
            qg[(r * n_q + 0) * 2 * hd + d]      = float(d == 0);
            qg[(r * n_q + 0) * 2 * hd + hd + d] = 0.0f;
            qg[(r * n_q + 1) * 2 * hd + d]      = float(d == 1);
            qg[(r * n_q + 1) * 2 * hd + hd + d] = d == 0 ? 20.0f : -20.0f;
        }
    }
    // Block K/V [B][n_kv][hd]: distinct rows so causal vs bidir differs.
    const float bk[B][2] = {{2, 0}, {0, 2}, {1, 1}};
    const float bv[B][2] = {{4, 4}, {8, 8}, {16, 16}};
    float blk_k[B * n_kv * hd], blk_v[B * n_kv * hd];
    for (int r = 0; r < B; ++r)
        for (int d = 0; d < hd; ++d) {
            blk_k[r * hd + d] = bk[r][d];
            blk_v[r * hd + d] = bv[r][d];
        }

    float out[B * n_q * hd], out_bi[B * n_q * hd];
    ok &= uka::dfly2_qsa_attention_ref(qg, blk_k, blk_v, B, n_q, n_kv, hd,
                                       ctx, sel, true, out);
    ok &= uka::dfly2_qsa_attention_ref(qg, blk_k, blk_v, B, n_q, n_kv, hd,
                                       ctx, sel, false, out_bi);

    // Hand-computed row0/head0: ctx positions {0,1} + block row {0}.
    // q=[1,0], scale=1/sqrt2 -> scores: p0 = 1/sqrt2, p1 = 0, blk0 = 2/sqrt2.
    const float s = 1.0f / std::sqrt(2.0f);
    const float s0 = s, s1 = 0.0f, s2 = 2.0f * s;       // s2 is the max
    const float e0 = std::exp(s0 - s2), e1 = std::exp(s1 - s2), e2 = 1.0f;
    const float den = e0 + e1 + e2;
    const float ex0 = (e0 * vvals[0][0] + e1 * vvals[1][0] + e2 * bv[0][0]) / den * 0.5f;
    const float ex1 = (e0 * vvals[0][1] + e1 * vvals[1][1] + e2 * bv[0][1]) / den * 0.5f;
    ok &= std::fabs(out[0] - ex0) < 1e-5f && std::fabs(out[1] - ex1) < 1e-5f;

    // Row0/head1: q=[0,1] -> scores p0:0, p1:1/sqrt2, blk0:0; max = 1/sqrt2.
    const float f0 = std::exp(-s), f1 = 1.0f, f2 = std::exp(-s);
    const float den1 = f0 + f1 + f2;
    const float gy = 1.0f / (1.0f + std::exp(-20.0f));   // ~= 1
    const float ey = (f0 * vvals[0][0] + f1 * vvals[1][0] + f2 * bv[0][0]) / den1 * gy;
    ok &= std::fabs(out[hd] - ey) < 1e-4f;
    ok &= std::fabs(out[hd + 1]) < 1e-4f * std::fabs(ey + 1.0f) + 1e-6f;  // gate ~0

    // Causal row0 sees only block row0; bidirectional row0 sees rows 0..2.
    ok &= std::fabs(out[0] - out_bi[0]) > 1e-3f;
    // Row B-1 is identical in both modes (causal sees all rows anyway).
    const int last = (B - 1) * n_q * hd;
    for (int i = 0; i < n_q * hd; ++i)
        ok &= std::fabs(out[last + i] - out_bi[last + i]) < 1e-6f;

    // No context selected -> block-only attention still runs.
    uka::Dfly2SparseIndex empty_sel{};
    empty_sel.tile_ids = tiles; empty_sel.n_tiles = 0;
    empty_sel.tile_size = 4; empty_sel.anchor_pos = 1;
    ok &= uka::dfly2_qsa_attention_ref(qg, blk_k, blk_v, B, n_q, n_kv, hd,
                                       ctx, empty_sel, true, out);
    return ok;
}

} // namespace

int main() {
    const std::string root = "dfly2_loader_test_out";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);

    check(test_untied_shared_head(root + "/untied_shared"),
          "load: untied head via shared_head.safetensors + all optional groups");
    check(test_tied_in_model(root + "/tied_model"),
          "load: tied head inside model.safetensors");
    check(test_tied_shared_head(root + "/tied_shared"),
          "load: tied head via shared_head.safetensors (token_embd only)");
    check(test_direct_file(root + "/direct"),
          "load: direct .safetensors path + output.weight alias");
    check(test_negatives(root),
          "negative: missing/dtype/shape/embedding/offsets rejected");
    check(test_expand(),
          "qsa: sparse tile expansion (anchor cap, dedup, kv bound, overflow)");
    check(test_qsa_ref(),
          "qsa: gated sparse attention host reference vs hand-computed");

    if (g_fails) {
        std::printf("\nFAILED: %d/%d checks\n", g_fails, g_checks);
        return 1;
    }
    std::printf("\nALL PASS (%d checks)\n", g_checks);
    return 0;
}
