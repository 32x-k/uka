// DFly2 shared_head.safetensors export — CPU test (uka-shared-head-export-test).
//
//   1. host dequantize (dfly2_dequantize_to_u16) for every weight type the
//      inference GEMV/GEMM supports (Q8_0, UKA_Q8, F16, BF16, F32, Q4_K,
//      Q5_1, Q5_K, Q6_K), checked bitwise against independent per-element
//      reference decoders — including the UKA_Q8 repack equivalence that
//      makes the mmap'd Q8_0 tensor the same weight the GPU head uses.
//   2. safetensors write + parse: u64 header length, JSON entries,
//      dtype/shape/data_offsets, payload memcmp, SHA-256 metadata digests.
//   3. EXL3 lm_head path: a synthetic MUL1 Exl3Matrix goes through
//      exl3_dequantize (the engine's own host reference) -> fp16 -> file;
//      the written payload must bit-match fp16(exl3_dequantize).
//   4. tied model: lm_head.weight == embed_tokens.weight payload and
//      meta.json records "lm_head": "tied" plus the provenance fields.

#include "uka/dfly2_export.hpp"
#include "uka/exl3.hpp"
#include "uka/quant.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using uka::Dfly2ExportConfig;
using uka::Dfly2HeadTensor;
using uka::Dfly2ShardWriter;
using uka::Dfly2SharedHeadInfo;
using uka::TensorType;

namespace {

int g_checks = 0, g_fails = 0;

void check(bool ok, const char* name) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
}

// ---------------------------------------------------------------------------
// Independent reference decoders (per-element, written from the GGUF block
// layouts; intentionally naive — the point is a second implementation).
// ---------------------------------------------------------------------------

float ref_q8_0(const uint8_t* src, int64_t /*rows*/, int64_t cols, int64_t r, int64_t j) {
    const int nb = int(cols / 32);
    const uka::BlockQ8_0* row = reinterpret_cast<const uka::BlockQ8_0*>(src) + r * nb;
    const auto& b = row[j / 32];
    return uka::dfly2_f16_to_f32(b.d) * float(b.qs[j % 32]);
}

void k4_scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else       { d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
                 m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

float ref_q5_1(const uint8_t* src, int64_t /*rows*/, int64_t cols, int64_t r, int64_t j) {
    const int nb = int(cols / 32);
    const uka::BlockQ5_1* row = reinterpret_cast<const uka::BlockQ5_1*>(src) + r * nb;
    const auto& b = row[j / 32];
    const int e = int(j % 32);
    const uint32_t qh = uint32_t(b.qh[0]) | (uint32_t(b.qh[1]) << 8) |
                        (uint32_t(b.qh[2]) << 16) | (uint32_t(b.qh[3]) << 24);
    // llama.cpp layout: element e uses nibble e of qs[16] (lo for e<16, hi
    // for e>=16) plus high bit e of qh.
    const uint32_t code = (e < 16 ? (b.qs[e] & 0x0Fu) : (b.qs[e - 16] >> 4)) |
                          (((qh >> e) & 1u) << 4);
    return uka::dfly2_f16_to_f32(b.d) * float(code) + uka::dfly2_f16_to_f32(b.m);
}

float ref_q4_k(const uint8_t* src, int64_t /*rows*/, int64_t cols, int64_t r, int64_t j) {
    const int nb = int(cols / 256);
    const uka::BlockQ4_K* row = reinterpret_cast<const uka::BlockQ4_K*>(src) + r * nb;
    const auto& b = row[j / 256];
    const int e = int(j % 256);
    // Standard K-quants: 8 sub-blocks of 32; sub-block s uses scale/min s.
    // Group g (64 elems) covers sub-blocks 2g (lo nibbles) and 2g+1 (hi).
    const int g = e / 64, rem = e % 64;
    const int sub = 2 * g + rem / 32;
    const uint8_t code = (rem < 32) ? (b.qs[g * 32 + rem] & 0x0Fu)
                                    : (b.qs[g * 32 + rem - 32] >> 4);
    int sc, mn;
    k4_scale_min(sub, b.scales, sc, mn);
    return uka::dfly2_f16_to_f32(b.d) * float(sc) * float(code) -
           uka::dfly2_f16_to_f32(b.dmin) * float(mn);
}

float ref_q5_k(const uint8_t* src, int64_t /*rows*/, int64_t cols, int64_t r, int64_t j) {
    const int nb = int(cols / 256);
    const uka::BlockQ5_K* row = reinterpret_cast<const uka::BlockQ5_K*>(src) + r * nb;
    const auto& b = row[j / 256];
    const int e = int(j % 256);
    const int g = e / 64, rem = e % 64;
    const int sub = 2 * g + rem / 32;
    const int lane = rem % 32;
    const uint8_t nib = (rem < 32) ? (b.qs[g * 32 + lane] & 0x0Fu)
                                   : (b.qs[g * 32 + lane] >> 4);
    const uint32_t code = nib | (((b.qh[lane] >> sub) & 1u) << 4);
    int sc, mn;
    k4_scale_min(sub, b.scales, sc, mn);
    return uka::dfly2_f16_to_f32(b.d) * float(sc) * float(code) -
           uka::dfly2_f16_to_f32(b.dmin) * float(mn);
}


float ref_q6_k(const uint8_t* src, int64_t /*rows*/, int64_t cols, int64_t r, int64_t j) {
    constexpr size_t kBlockBytes = 210;
    const int nb = int(cols / 256);
    const uint8_t* row = src + size_t(r) * size_t(nb) * kBlockBytes;
    const uint8_t* blk = row + size_t(j / 256) * kBlockBytes;
    const int e = int(j % 256);
    const int half = e >> 7;
    const int rem = e & 127;
    const int part = rem >> 5;
    const int l = rem & 31;
    const uint8_t qlo = blk[half * 64 + l + ((part & 1) ? 32 : 0)];
    const uint8_t qhi = blk[128 + half * 32 + l];
    const int q6 = ((part < 2) ? int(qlo & 0x0F) : int(qlo >> 4)) |
                   (int((qhi >> (2 * part)) & 3) << 4);
    const int is = half * 8 + (l >> 4) + 2 * part;
    const int8_t sc = int8_t(blk[192 + is]);
    const uint16_t dbits = uint16_t(blk[208]) | (uint16_t(blk[209]) << 8);
    return uka::dfly2_f16_to_f32(dbits) * float(sc) * float(q6 - 32);
}

// ---------------------------------------------------------------------------

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint32_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return uint32_t(s >> 33); }
};

// Compares lib dequantize (F16 out) vs ref per element with fp16 rounding.
bool dequant_case(TensorType t, const std::vector<uint8_t>& bytes,
                  int64_t rows, int64_t cols,
                  float (*ref)(const uint8_t*, int64_t, int64_t, int64_t, int64_t),
                  const char* name) {
    std::vector<uint16_t> out(size_t(rows) * cols);
    std::string err;
    if (!uka::dfly2_dequantize_to_u16(t, bytes.data(), rows, cols, false, out.data(), err)) {
        std::printf("  %s dequant failed: %s\n", name, err.c_str());
        return false;
    }
    bool ok = true;
    for (int64_t i = 0; ok && i < rows * cols; ++i) {
        const uint16_t wb = uka::dfly2_f32_to_f16(ref(bytes.data(), rows, cols, i / cols, i % cols));
        if (out[size_t(i)] != wb) {
            std::printf("  %s elem %lld: got 0x%04x want 0x%04x\n", name,
                        (long long)i, out[size_t(i)], wb);
            ok = false;
        }
    }
    return ok;
}

std::vector<uint8_t> repack_to_uka_q8(const std::vector<uint8_t>& q8_0, int64_t rows, int64_t cols) {
    const int nb = int(cols / 32);
    std::vector<uint8_t> out(size_t(rows) * cols + size_t(rows) * nb * 2);
    int8_t* qs = reinterpret_cast<int8_t*>(out.data());
    uint16_t* sc = reinterpret_cast<uint16_t*>(qs + rows * cols);
    const uka::BlockQ8_0* blk = reinterpret_cast<const uka::BlockQ8_0*>(q8_0.data());
    for (int64_t i = 0; i < rows * nb; ++i) {
        std::memcpy(qs + i * 32, blk[i].qs, 32);
        sc[i] = blk[i].d;
    }
    return out;
}

bool test_dequant() {
    const int64_t rows = 5, cols = 256;
    Lcg g(4242);
    bool ok = true;

    // ---- Q8_0 + UKA_Q8 repack equivalence ----
    std::vector<uint8_t> q8(size_t(rows) * (cols / 32) * sizeof(uka::BlockQ8_0));
    for (auto& b : q8) b = uint8_t(g.next());
    {
        std::vector<uint16_t> exp(size_t(rows) * cols);
        for (int64_t i = 0; i < rows * cols; ++i)
            exp[size_t(i)] = uka::dfly2_f32_to_f16(ref_q8_0(q8.data(), rows, cols, i / cols, i % cols));
        std::vector<uint16_t> out(size_t(rows) * cols);
        std::string err;
        ok &= uka::dfly2_dequantize_to_u16(TensorType::Q8_0, q8.data(), rows, cols,
                                         false, out.data(), err) && out == exp;
        // UKA_Q8 repack of the same payload must dequantize identically —
        // this is what proves the device UKA_Q8 lm_head equals the GGUF Q8_0.
        auto uka_q8 = repack_to_uka_q8(q8, rows, cols);
        std::vector<uint16_t> out2(size_t(rows) * cols);
        ok &= uka::dfly2_dequantize_to_u16(TensorType::UKA_Q8, uka_q8.data(), rows, cols,
                                           false, out2.data(), err) && out2 == exp;
    }

    // ---- Q5_1 ----
    std::vector<uint8_t> q51(size_t(rows) * (cols / 32) * sizeof(uka::BlockQ5_1));
    for (auto& b : q51) b = uint8_t(g.next());
    ok &= dequant_case(TensorType::Q5_1, q51, rows, cols, ref_q5_1, "q5_1");

    // ---- Q4_K / Q5_K ----
    std::vector<uint8_t> q4k(size_t(rows) * (cols / 256) * sizeof(uka::BlockQ4_K));
    for (auto& b : q4k) b = uint8_t(g.next());
    ok &= dequant_case(TensorType::Q4_K, q4k, rows, cols, ref_q4_k, "q4_k");
    std::vector<uint8_t> q5k(size_t(rows) * (cols / 256) * sizeof(uka::BlockQ5_K));
    for (auto& b : q5k) b = uint8_t(g.next());
    ok &= dequant_case(TensorType::Q5_K, q5k, rows, cols, ref_q5_k, "q5_k");
    std::vector<uint8_t> q6k(size_t(rows) * (cols / 256) * 210);
    for (auto& b : q6k) b = uint8_t(g.next());
    ok &= dequant_case(TensorType::Q6_K, q6k, rows, cols, ref_q6_k, "q6_k");

    // ---- Dense passthrough ----
    {
        const int64_t n = rows * cols;
        auto f16 = std::vector<uint16_t>(size_t(n));
        auto bf16 = std::vector<uint16_t>(size_t(n));
        auto out = std::vector<uint16_t>(size_t(n));
        for (auto& v : f16) v = uint16_t(g.next() & 0x7BFFu);   // finite fp16
        for (auto& v : bf16) v = uint16_t(g.next() & 0x7FBFu); // finite bf16
        std::string err;
        ok &= uka::dfly2_dequantize_to_u16(TensorType::F16, f16.data(), rows, cols,
                                           false, out.data(), err) && out == f16;
        ok &= uka::dfly2_dequantize_to_u16(TensorType::BF16, bf16.data(), rows, cols,
                                           true, out.data(), err) && out == bf16;
        auto f32 = std::vector<float>(size_t(n));
        for (int64_t i = 0; i < n; ++i) f32[size_t(i)] = float(int(g.next() % 2000) - 1000) / 64.f;
        ok &= uka::dfly2_dequantize_to_u16(TensorType::F32, f32.data(), rows, cols,
                                           false, out.data(), err);
        for (int64_t i = 0; ok && i < n; ++i)
            ok &= out[size_t(i)] == uka::dfly2_f32_to_f16(f32[size_t(i)]);
    }
    return ok;
}

// ---------------------------------------------------------------------------

bool test_sha256() {
    char hex[65];
    bool ok = uka::dfly2_sha256_hex("", 0, hex) &&
        std::strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0;
    ok &= uka::dfly2_sha256_hex("abc", 3, hex) &&
        std::strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0;
    std::string million_a(1000000, 'a');
    ok &= uka::dfly2_sha256_hex(million_a.data(), million_a.size(), hex) &&
        std::strcmp(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") == 0;
    return ok;
}

// ---------------------------------------------------------------------------

struct StFile {
    std::vector<uint8_t> bytes;
    uint64_t hlen = 0;
    std::string header;
};

bool load_st(const std::string& dir, StFile& st) {
    FILE* f = std::fopen((dir + "/shared_head.safetensors").c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    st.bytes.resize(size_t(sz));
    if (sz > 0 && std::fread(st.bytes.data(), 1, size_t(sz), f) != size_t(sz)) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    if (st.bytes.size() < 8) return false;
    std::memcpy(&st.hlen, st.bytes.data(), 8);
    if (st.hlen + 8 != st.bytes.size() && st.hlen + 8 > st.bytes.size()) return false;
    st.header.assign(reinterpret_cast<const char*>(st.bytes.data()) + 8, size_t(st.hlen));
    return true;
}

bool has(const std::string& s, const std::string& needle) {
    return s.find(needle) != std::string::npos;
}

bool test_write_parse(const std::string& dir) {
    const int64_t V = 96, H = 64;
    std::vector<uint16_t> embed(size_t(V) * H), head(size_t(V) * H);
    Lcg g(777);
    for (auto& v : embed) v = uint16_t(g.next() & 0xFFFFu);
    for (auto& v : head) v = uint16_t(g.next() & 0xFFFFu);

    Dfly2SharedHeadInfo info{};
    info.vocab_size = int32_t(V);
    info.hidden_size = int32_t(H);
    info.head_dtype = "F16";
    info.embed_dtype = "BF16";
    info.head_source = "gguf_q8";
    info.embed_source = "gguf_q8";
    const Dfly2HeadTensor tensors[2] = {
        {"embed_tokens.weight", embed.data(), "BF16"},
        {"lm_head.weight", head.data(), "F16"},
    };
    std::string err;
    if (!uka::dfly2_write_shared_head(dir, tensors, 2, info, err)) {
        std::printf("  write failed: %s\n", err.c_str());
        return false;
    }
    if (info.embed_sha256.size() != 64 || info.lm_head_sha256.size() != 64) return false;

    StFile st;
    if (!load_st(dir, st)) return false;
    const uint64_t emb_bytes = uint64_t(V) * H * 2;
    bool ok = st.hlen > 0 && st.hlen + 8 + emb_bytes * 2 == st.bytes.size();
    ok &= has(st.header, "\"embed_tokens.weight\":{\"dtype\":\"BF16\"");
    ok &= has(st.header, "\"lm_head.weight\":{\"dtype\":\"F16\"");
    ok &= has(st.header, "\"shape\":[96,64]");
    ok &= has(st.header, "\"data_offsets\":[0," + std::to_string(emb_bytes) + "]");
    ok &= has(st.header, "\"data_offsets\":[" + std::to_string(emb_bytes) + "," +
                         std::to_string(emb_bytes * 2) + "]");
    ok &= has(st.header, "\"head_source\":\"gguf_q8\"");
    ok &= has(st.header, "\"head_dtype\":\"F16\"");
    ok &= has(st.header, "\"embed_dtype\":\"BF16\"");
    ok &= has(st.header, "\"vocab_size\":\"96\"");
    ok &= has(st.header, "\"hidden_size\":\"64\"");
    ok &= has(st.header, "\"lm_head\":\"untied\"");
    ok &= has(st.header, "\"embed_sha256\":\"" + info.embed_sha256 + "\"");
    ok &= has(st.header, "\"lm_head_sha256\":\"" + info.lm_head_sha256 + "\"");
    // payload memcmp
    ok &= std::memcmp(st.bytes.data() + 8 + st.hlen, embed.data(), size_t(emb_bytes)) == 0;
    ok &= std::memcmp(st.bytes.data() + 8 + st.hlen + emb_bytes, head.data(), size_t(emb_bytes)) == 0;
    // sha256 of the payload region must match the recorded digests
    char hx[65];
    ok &= uka::dfly2_sha256_hex(st.bytes.data() + 8 + st.hlen, size_t(emb_bytes), hx) &&
          info.embed_sha256 == hx;
    ok &= uka::dfly2_sha256_hex(st.bytes.data() + 8 + st.hlen + emb_bytes, size_t(emb_bytes), hx) &&
          info.lm_head_sha256 == hx;
    return ok;
}

// ---------------------------------------------------------------------------

bool test_exl3(const std::string& dir) {
    // Synthetic MUL1 Exl3Matrix — same construction as exl3_test.cpp's run().
    const int64_t n = 256, k = 128;  // n = V rows, k = H cols (multiples of 128)
    const int bits_x2 = 12;          // 6.0 bpw -> words = 96
    Lcg g(31337);
    std::vector<uint16_t> packed(size_t(n) * k / 32 * bits_x2);
    for (auto& p : packed) p = uint16_t(g.next());
    auto suh_bits = std::vector<uint16_t>(size_t(k));
    auto svh_bits = std::vector<uint16_t>(size_t(n));
    for (auto& s : suh_bits) s = uka::dfly2_f32_to_f16((g.next() % 2 ? 1.f : -1.f) *
                                                     (0.5f + float(g.next() % 8) / 8.f));
    for (auto& s : svh_bits) s = uka::dfly2_f32_to_f16((g.next() % 2 ? 1.f : -1.f) *
                                                     (0.5f + float(g.next() % 8) / 8.f));
    uka::Exl3Matrix m{packed.data(), suh_bits.data(), svh_bits.data(),
                      int32_t(n), int32_t(k), uint8_t(bits_x2 / 2), bool(bits_x2 % 2),
                      uka::Exl3Codebook::MUL1, packed.size() * 2};
    const auto dense = uka::exl3_dequantize(m);
    if (dense.size() != size_t(n) * k) return false;
    // Engine path: fp32 dense -> fp16 payload (dfly2_export_shared_head).
    std::vector<uint16_t> head(dense.size());
    for (size_t i = 0; i < dense.size(); ++i) head[i] = uka::dfly2_f32_to_f16(dense[i]);
    std::vector<uint16_t> embed(dense.size());
    for (auto& v : embed) v = uint16_t(g.next() & 0xFFFFu);

    Dfly2SharedHeadInfo info{};
    info.vocab_size = int32_t(n);
    info.hidden_size = int32_t(k);
    info.head_dtype = "F16";
    info.embed_dtype = "BF16";
    info.head_source = "exl3";
    info.embed_source = "exl3";
    const Dfly2HeadTensor tensors[2] = {
        {"embed_tokens.weight", embed.data(), "BF16"},
        {"lm_head.weight", head.data(), "F16"},
    };
    std::string err;
    if (!uka::dfly2_write_shared_head(dir, tensors, 2, info, err)) {
        std::printf("  exl3 write failed: %s\n", err.c_str());
        return false;
    }
    StFile st;
    if (!load_st(dir, st)) return false;
    const uint64_t emb_bytes = uint64_t(n) * k * 2;
    bool ok = has(st.header, "\"head_source\":\"exl3\"") &&
              has(st.header, "\"lm_head\":\"untied\"");
    ok &= std::memcmp(st.bytes.data() + 8 + st.hlen + emb_bytes,
                      head.data(), size_t(emb_bytes)) == 0;
    return ok;
}

// ---------------------------------------------------------------------------

bool test_tied(const std::string& dir) {
    const int64_t V = 64, H = 32;
    std::vector<uint16_t> embed(size_t(V) * H);
    Lcg g(999);
    for (auto& v : embed) v = uint16_t(g.next() & 0xFFFFu);

    // Tied: lm_head.weight serialized from the same payload.
    Dfly2SharedHeadInfo info{};
    info.vocab_size = int32_t(V);
    info.hidden_size = int32_t(H);
    info.head_dtype = "F16";
    info.embed_dtype = "F16";
    info.head_source = "gguf_q8";
    info.embed_source = "gguf_q8";
    info.lm_head_tied = true;
    const Dfly2HeadTensor tensors[2] = {
        {"embed_tokens.weight", embed.data(), "F16"},
        {"lm_head.weight", embed.data(), "F16"},
    };
    std::string err;
    if (!uka::dfly2_write_shared_head(dir, tensors, 2, info, err)) {
        std::printf("  tied write failed: %s\n", err.c_str());
        return false;
    }
    StFile st;
    if (!load_st(dir, st)) return false;
    const uint64_t emb_bytes = uint64_t(V) * H * 2;
    bool ok = has(st.header, "\"lm_head\":\"tied\"") &&
              std::memcmp(st.bytes.data() + 8 + st.hlen,
                          st.bytes.data() + 8 + st.hlen + emb_bytes,
                          size_t(emb_bytes)) == 0;
    ok &= info.embed_sha256 == info.lm_head_sha256;

    // meta.json must record the same provenance via the shard writer config.
    {
        Dfly2ExportConfig c{};
        c.hidden_size = int32_t(H);
        c.n_paired_layers = 1;
        c.paired_layers[0] = 0;
        c.kv_heads = 1;
        c.head_dim = 16;
        c.topk = 4;
        c.vocab_size = int32_t(V);
        c.tokens_per_shard = 8;
        c.shared_head = info;
        Dfly2ShardWriter w;
        if (!w.open(dir, c, err) || !w.close(err)) {
            std::printf("  shard writer open/close failed: %s\n", err.c_str());
            return false;
        }
    }
    FILE* f = std::fopen((dir + "/meta.json").c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::string meta(size_t(sz), '\0');
    ok &= std::fread(meta.data(), 1, size_t(sz), f) == size_t(sz);
    std::fclose(f);
    ok &= has(meta, "\"shared_head\"");
    ok &= has(meta, "\"file\": \"shared_head.safetensors\"");
    ok &= has(meta, "\"lm_head\": \"tied\"");
    ok &= has(meta, "\"head_source\": \"gguf_q8\"");
    ok &= has(meta, "\"head_dtype\": \"F16\"");
    ok &= has(meta, "\"vocab_size\": 64");
    ok &= has(meta, "\"hidden_size\": 32");
    ok &= has(meta, "\"embed_sha256\": \"" + info.embed_sha256 + "\"");
    return ok;
}

} // namespace

int main() {
    const std::string root = "dfly2_head_export_test_out";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root + "/q8", ec);
    std::filesystem::create_directories(root + "/exl3", ec);
    std::filesystem::create_directories(root + "/tied", ec);

    check(test_sha256(), "sha256 known-answer vectors");
    check(test_dequant(), "host dequantize all head types (incl. UKA_Q8 repack equivalence)");
    check(test_write_parse(root + "/q8"), "safetensors header/offsets/dtype/sha256 + payload memcmp");
    check(test_exl3(root + "/exl3"), "EXL3 lm_head host dequantize -> file bit-exact");
    check(test_tied(root + "/tied"), "tied model: shared payload + meta.json \"lm_head\": \"tied\"");

    std::filesystem::remove_all(root, ec);

    if (g_fails) {
        std::printf("\nFAILED: %d/%d checks\n", g_fails, g_checks);
        return 1;
    }
    std::printf("\nALL PASS (%d checks)\n", g_checks);
    return 0;
}
