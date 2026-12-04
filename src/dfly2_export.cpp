// DFly2 Teacher Export — shard writer/reader (host-only; see header for format).
#include "uka/dfly2_export.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>

namespace uka {

// ---------------------------------------------------------------------------
// CRC-32 (IEEE, table-driven)
// ---------------------------------------------------------------------------

uint32_t dfly2_crc32(const void* data, size_t bytes) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int j = 0; j < 8; ++j) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < bytes; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

// ---------------------------------------------------------------------------
// Top-K logits + residual mass
// ---------------------------------------------------------------------------

void dfly2_topk_residual(const float* logits, int n, int k,
                         int32_t* ids_out, float* vals_out, float* residual_out) {
    if (n <= 0 || k <= 0) {
        if (residual_out) *residual_out = 1.0f;
        return;
    }
    k = std::min(k, n);
    std::vector<int32_t> idx((size_t(n)));
    for (int i = 0; i < n; ++i) idx[size_t(i)] = i;
    auto better = [&](int32_t a, int32_t b) {
        return (logits[a] > logits[b]) || (logits[a] == logits[b] && a < b);
    };
    std::nth_element(idx.begin(), idx.begin() + k, idx.end(), better);
    std::sort(idx.begin(), idx.begin() + k, better);

    float max_logit = logits[idx[0]];
    double sum_exp = 0.0;
    for (int i = 0; i < n; ++i) sum_exp += std::exp(double(logits[i]) - double(max_logit));
    double top_exp = 0.0;
    for (int j = 0; j < k; ++j) {
        ids_out[j] = idx[size_t(j)];
        vals_out[j] = logits[idx[size_t(j)]];
        top_exp += std::exp(double(vals_out[j]) - double(max_logit));
    }
    if (residual_out) {
        *residual_out = (sum_exp > 0.0) ? float(1.0 - top_exp / sum_exp) : 0.0f;
        if (*residual_out < 0.0f) *residual_out = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Shared-head host dequantization (mirrors the device GEMV/GEMM semantics)
// ---------------------------------------------------------------------------

namespace {

inline float bf16_bits_to_f32(uint16_t b) {
    const uint32_t x = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    return uint16_t((x + 0x7FFFu + ((x >> 16) & 1u)) >> 16);
}

inline uint16_t f32_to_head_u16(float f, bool bf16) {
    return bf16 ? f32_to_bf16(f) : dfly2_f32_to_f16(f);
}

// 6-bit packed scale/min decode shared by Q4_K and Q5_K super-blocks.
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

} // namespace

bool dfly2_dequantize_to_u16(TensorType type, const void* src,
                             int64_t rows, int64_t cols,
                             bool bf16_out, uint16_t* dst, std::string& err) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        err = "dfly2_dequantize_to_u16: bad arguments";
        return false;
    }
    const size_t n = size_t(rows) * size_t(cols);
    switch (type) {
    case TensorType::F32: {
        const float* p = static_cast<const float*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_head_u16(p[i], bf16_out);
        return true;
    }
    case TensorType::F16: {
        const uint16_t* p = static_cast<const uint16_t*>(src);
        if (!bf16_out) { std::memcpy(dst, p, n * 2); return true; }
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(dfly2_f16_to_f32(p[i]));
        return true;
    }
    case TensorType::BF16: {
        const uint16_t* p = static_cast<const uint16_t*>(src);
        if (bf16_out) { std::memcpy(dst, p, n * 2); return true; }
        for (size_t i = 0; i < n; ++i) dst[i] = dfly2_f32_to_f16(bf16_bits_to_f32(p[i]));
        return true;
    }
    case TensorType::Q8_0: {
        if (cols % 32) { err = "Q8_0 head export: cols not a multiple of 32"; return false; }
        const int nb = int(cols / 32);
        const BlockQ8_0* row = static_cast<const BlockQ8_0*>(src);
        for (int64_t r = 0; r < rows; ++r, row += nb)
            for (int b = 0; b < nb; ++b) {
                const float d = dfly2_f16_to_f32(row[b].d);
                for (int j = 0; j < 32; ++j)
                    dst[size_t(r) * cols + b * 32 + j] =
                        f32_to_head_u16(d * float(row[b].qs[j]), bf16_out);
            }
        return true;
    }
    case TensorType::UKA_Q8: {
        if (cols % 32) { err = "UKA_Q8 head export: cols not a multiple of 32"; return false; }
        const int nb = int(cols / 32);
        const int8_t* qs = static_cast<const int8_t*>(src);
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(qs + size_t(rows) * cols);
        for (int64_t r = 0; r < rows; ++r)
            for (int b = 0; b < nb; ++b) {
                const float d = dfly2_f16_to_f32(sc[size_t(r) * nb + b]);
                const int8_t* q = qs + size_t(r) * cols + b * 32;
                for (int j = 0; j < 32; ++j)
                    dst[size_t(r) * cols + b * 32 + j] =
                        f32_to_head_u16(d * float(q[j]), bf16_out);
            }
        return true;
    }
    case TensorType::Q5_1: {
        if (cols % 32) { err = "Q5_1 head export: cols not a multiple of 32"; return false; }
        const int nb = int(cols / 32);
        const BlockQ5_1* row = static_cast<const BlockQ5_1*>(src);
        for (int64_t r = 0; r < rows; ++r, row += nb)
            for (int b = 0; b < nb; ++b) {
                const BlockQ5_1& blk = row[b];
                const float d = dfly2_f16_to_f32(blk.d);
                const float m = dfly2_f16_to_f32(blk.m);
                const uint32_t qh = uint32_t(blk.qh[0]) | (uint32_t(blk.qh[1]) << 8) |
                                    (uint32_t(blk.qh[2]) << 16) | (uint32_t(blk.qh[3]) << 24);
                for (int j = 0; j < 32; ++j) {
                    const uint8_t qb = blk.qs[j & 15];
                    const uint32_t code = (j < 16 ? (qb & 0x0Fu) : (qb >> 4)) |
                                          (((qh >> j) & 1u) << 4);
                    dst[size_t(r) * cols + b * 32 + j] =
                        f32_to_head_u16(d * float(code) + m, bf16_out);
                }
            }
        return true;
    }
    case TensorType::Q4_K: {
        if (cols % 256) { err = "Q4_K head export: cols not a multiple of 256"; return false; }
        const int nb = int(cols / 256);
        const BlockQ4_K* row = static_cast<const BlockQ4_K*>(src);
        for (int64_t r = 0; r < rows; ++r, row += nb)
            for (int b = 0; b < nb; ++b) {
                const BlockQ4_K& blk = row[b];
                const float d = dfly2_f16_to_f32(blk.d);
                const float dmin = dfly2_f16_to_f32(blk.dmin);
                for (int j = 0; j < 256; ++j) {
                    const int p = j / 64, rem = j % 64, half = rem / 32, off = rem % 32;
                    const int sub = 2 * p + half;
                    uint8_t sc, mn;
                    get_scale_min_k4(sub, blk.scales, sc, mn);
                    const uint8_t qb = blk.qs[p * 32 + off];
                    const uint32_t code = half ? (qb >> 4) : (qb & 0x0Fu);
                    dst[size_t(r) * cols + b * 256 + j] =
                        f32_to_head_u16(d * float(sc) * float(code) - dmin * float(mn), bf16_out);
                }
            }
        return true;
    }
    case TensorType::Q5_K: {
        if (cols % 256) { err = "Q5_K head export: cols not a multiple of 256"; return false; }
        const int nb = int(cols / 256);
        const BlockQ5_K* row = static_cast<const BlockQ5_K*>(src);
        for (int64_t r = 0; r < rows; ++r, row += nb)
            for (int b = 0; b < nb; ++b) {
                const BlockQ5_K& blk = row[b];
                const float d = dfly2_f16_to_f32(blk.d);
                const float dmin = dfly2_f16_to_f32(blk.dmin);
                for (int j = 0; j < 256; ++j) {
                    const int p = j / 64, rem = j % 64, half = rem / 32, lane = rem % 32;
                    const int sub = 2 * p + half;
                    uint8_t sc, mn;
                    get_scale_min_k4(sub, blk.scales, sc, mn);
                    const uint8_t qb = blk.qs[p * 32 + lane];
                    const uint32_t code = (half ? (qb >> 4) : (qb & 0x0Fu)) |
                                          (((blk.qh[lane] >> sub) & 1u) << 4);
                    dst[size_t(r) * cols + b * 256 + j] =
                        f32_to_head_u16(d * float(sc) * float(code) - dmin * float(mn), bf16_out);
                }
            }
        return true;
    }
    case TensorType::Q6_K: {
        if (cols % 256) { err = "Q6_K head export: cols not a multiple of 256"; return false; }
        const int nb = int(cols / 256);
        constexpr size_t kBlockBytes = 210; // ql[128] + qh[64] + i8 scales[16] + fp16 super-scale
        const uint8_t* row = static_cast<const uint8_t*>(src);
        for (int64_t r = 0; r < rows; ++r, row += size_t(nb) * kBlockBytes) {
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + size_t(b) * kBlockBytes;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
                uint16_t dbits;
                std::memcpy(&dbits, blk + 208, 2);
                const float d = dfly2_f16_to_f32(dbits);
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* qhl = ql + half * 64;
                    const uint8_t* qhh = qh + half * 32;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16 + half * 8;
                        const int q1 = int((qhl[l]      & 0x0F) | (((qhh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = int((qhl[l + 32] & 0x0F) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = int((qhl[l]      >>   4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = int((qhl[l + 32] >>   4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
                        const size_t base = size_t(r) * cols + size_t(b) * 256 + half * 128 + l;
                        dst[base]      = f32_to_head_u16(d * float(scales[is + 0]) * float(q1), bf16_out);
                        dst[base + 32] = f32_to_head_u16(d * float(scales[is + 2]) * float(q2), bf16_out);
                        dst[base + 64] = f32_to_head_u16(d * float(scales[is + 4]) * float(q3), bf16_out);
                        dst[base + 96] = f32_to_head_u16(d * float(scales[is + 6]) * float(q4), bf16_out);
                    }
                }
            }
        }
        return true;
    }
    default:
        err = std::string("dfly2_dequantize_to_u16: unsupported type ") + quant_spec(type).name;
        return false;
    }
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), host-only
// ---------------------------------------------------------------------------

namespace {

struct Sha256 {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t  buf[64];
    size_t   buf_len = 0;
    uint64_t total   = 0;

    static uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void block(const uint8_t* p) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(p[i * 4]) << 24) | (uint32_t(p[i * 4 + 1]) << 16) |
                   (uint32_t(p[i * 4 + 2]) << 8) | uint32_t(p[i * 4 + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3],
                 e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + mj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* p, size_t n) {
        total += n;
        while (n) {
            const size_t take = std::min(n, 64 - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            n -= take;
            if (buf_len == 64) {
                block(buf);
                buf_len = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        const uint64_t bits = total * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buf_len != 56) update(&zero, 1);
        uint8_t len8[8];
        for (int i = 0; i < 8; ++i) len8[i] = uint8_t(bits >> (56 - i * 8));
        update(len8, 8);
        for (int i = 0; i < 8; ++i) {
            out[i * 4]     = uint8_t(h[i] >> 24);
            out[i * 4 + 1] = uint8_t(h[i] >> 16);
            out[i * 4 + 2] = uint8_t(h[i] >> 8);
            out[i * 4 + 3] = uint8_t(h[i]);
        }
    }
};

} // namespace

bool dfly2_sha256_hex(const void* data, size_t bytes, char out_hex[65]) {
    if (!out_hex || (bytes && !data)) return false;
    Sha256 s;
    s.update(static_cast<const uint8_t*>(data), bytes);
    uint8_t d[32];
    s.finish(d);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out_hex[i * 2]     = hex[d[i] >> 4];
        out_hex[i * 2 + 1] = hex[d[i] & 15];
    }
    out_hex[64] = '\0';
    return true;
}

// ---------------------------------------------------------------------------
// shared_head.safetensors writer
// ---------------------------------------------------------------------------

bool dfly2_write_shared_head(const std::string& dir,
                             const Dfly2HeadTensor* tensors, int n_tensors,
                             Dfly2SharedHeadInfo& info,
                             std::string& err) {
    if (n_tensors <= 0 || !tensors || info.vocab_size <= 0 || info.hidden_size <= 0) {
        err = "dfly2_write_shared_head: bad arguments";
        return false;
    }
    const uint64_t elems = uint64_t(info.vocab_size) * uint64_t(info.hidden_size);
    std::vector<uint64_t> offs((size_t(n_tensors) + 1));
    char digests[8][65];
    for (int i = 0; i < n_tensors; ++i) {
        const Dfly2HeadTensor& t = tensors[i];
        if (!t.name || !t.data || !t.dtype ||
            (std::strcmp(t.dtype, "F16") != 0 && std::strcmp(t.dtype, "BF16") != 0)) {
            err = "dfly2_write_shared_head: invalid tensor entry";
            return false;
        }
        offs[size_t(i) + 1] = offs[size_t(i)] + elems * 2;
        if (i >= 8 || !dfly2_sha256_hex(t.data, size_t(elems) * 2, digests[i])) {
            err = "dfly2_write_shared_head: too many tensors or hash failed";
            return false;
        }
    }
    if (n_tensors >= 1) info.embed_sha256 = digests[0];
    if (n_tensors >= 2) info.lm_head_sha256 = digests[1];

    // JSON header: __metadata__ first, then tensor entries in array order.
    std::string header = "{\"__metadata__\":{";
    auto meta_kv = [&header](const char* k, const std::string& v) {
        if (header.back() != '{') header += ',';
        header += '\"';
        header += k;
        header += "\":\"";
        header += v;
        header += '\"';
    };
    meta_kv("format", "dfly2_shared_head");
    meta_kv("version", "1");
    meta_kv("head_dtype", info.head_dtype);
    meta_kv("embed_dtype", info.embed_dtype);
    meta_kv("head_source", info.head_source);
    meta_kv("embed_source", info.embed_source);
    meta_kv("vocab_size", std::to_string(info.vocab_size));
    meta_kv("hidden_size", std::to_string(info.hidden_size));
    meta_kv("lm_head", info.lm_head_tied ? "tied" : "untied");
    meta_kv("embed_sha256", info.embed_sha256);
    meta_kv("lm_head_sha256", info.lm_head_sha256);
    header += "}";
    for (int i = 0; i < n_tensors; ++i) {
        header += ",\"";
        header += tensors[i].name;
        header += "\":{\"dtype\":\"";
        header += tensors[i].dtype;
        header += "\",\"shape\":[";
        header += std::to_string(info.vocab_size);
        header += ',';
        header += std::to_string(info.hidden_size);
        header += "],\"data_offsets\":[";
        header += std::to_string(offs[size_t(i)]);
        header += ',';
        header += std::to_string(offs[size_t(i) + 1]);
        header += "]}";
    }
    header += '}';

    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) { err = "Cannot create export dir: " + dir; return false; }
    const std::string path = dir + "/shared_head.safetensors";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "Cannot write " + path; return false; }
    const uint64_t hlen = header.size();
    bool ok = std::fwrite(&hlen, 1, 8, f) == 8 &&
              std::fwrite(header.data(), 1, header.size(), f) == header.size();
    for (int i = 0; ok && i < n_tensors; ++i)
        ok = std::fwrite(tensors[i].data, 1, size_t(elems) * 2, f) == size_t(elems) * 2;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) { err = "shared_head.safetensors write failed"; return false; }
    return true;
}

// ---------------------------------------------------------------------------
// Sparse variable-region codec: [cnt_0..cnt_{P-1}] then ids per list
// ---------------------------------------------------------------------------

int dfly2_encode_sparse(int32_t* out, int n_lists,
                        const int32_t* const* lists, const int* cnts) {
    if (!out || n_lists <= 0 || !lists || !cnts) return 0;
    int total = 0;
    for (int i = 0; i < n_lists; ++i) total += std::max(0, cnts[i]);
    if (total == 0) return 0;
    int32_t* w = out;
    for (int i = 0; i < n_lists; ++i) *w++ = cnts[i];
    for (int i = 0; i < n_lists; ++i) {
        if (cnts[i] > 0 && lists[i]) {
            std::memcpy(w, lists[i], size_t(cnts[i]) * sizeof(int32_t));
        }
        w += cnts[i];
    }
    return int(w - out);
}

// ---------------------------------------------------------------------------
// Shard headers
// ---------------------------------------------------------------------------

namespace {

void put_u16(uint8_t*& p, uint16_t v) { std::memcpy(p, &v, 2); p += 2; }
void put_u32(uint8_t*& p, uint32_t v) { std::memcpy(p, &v, 4); p += 4; }
void put_i32(uint8_t*& p, int32_t v)  { std::memcpy(p, &v, 4); p += 4; }
void put_u64(uint8_t*& p, uint64_t v) { std::memcpy(p, &v, 8); p += 8; }

std::vector<uint8_t> make_bin_header(const Dfly2ExportConfig& c, uint32_t shard_index,
                                     uint64_t n_records, uint64_t var_bytes, uint64_t token_base) {
    std::vector<uint8_t> h(kDfly2HeaderBytes, 0);
    uint8_t* p = h.data();
    std::memcpy(p, kDfly2BinMagic, 8);      p += 8;   // 0   magic
    put_u32(p, kDfly2FormatVersion);                  // 8   version
    put_u32(p, kDfly2HeaderBytes);                    // 12  header size
    put_u32(p, uint32_t(c.hidden_size));              // 16
    put_u32(p, uint32_t(c.n_paired_layers));          // 20
    for (int i = 0; i < 8; ++i) put_i32(p, c.paired_layers[i]); // 24..55
    put_u32(p, uint32_t(c.kv_heads));                 // 56
    put_u32(p, uint32_t(c.head_dim));                 // 60
    put_u32(p, uint32_t(c.topk));                     // 64
    put_u32(p, uint32_t(c.tile_size));                // 68
    put_u32(p, uint32_t(c.sink_tiles));               // 72
    put_u32(p, uint32_t(c.topk_tiles));               // 76
    put_u32(p, uint32_t(c.local_tiles));              // 80
    put_u32(p, (c.write_taps ? 1u : 0u) | (c.kv_int8_source ? 2u : 0u)); // 84 flags
    put_u32(p, shard_index);                          // 88
    put_u32(p, c.fixed_record_bytes());               // 92
    put_u64(p, n_records);                            // 96
    put_u64(p, var_bytes);                            // 104
    put_u64(p, token_base);                           // 112
    put_u32(p, uint32_t(c.vocab_size));               // 120
    const uint32_t crc = dfly2_crc32(h.data(), size_t(p - h.data())); // 124
    put_u32(p, crc);
    return h;
}

std::vector<uint8_t> make_idx_header(uint32_t shard_index, uint64_t n_records, uint64_t token_base) {
    std::vector<uint8_t> h(kDfly2HeaderBytes, 0);
    uint8_t* p = h.data();
    std::memcpy(p, kDfly2IdxMagic, 8);      p += 8;   // 0   magic
    put_u32(p, kDfly2FormatVersion);                  // 8   version
    put_u32(p, kDfly2HeaderBytes);                    // 12  header size
    put_u32(p, shard_index);                          // 16
    put_u32(p, 16u);                                  // 20  entry bytes (off,len)
    put_u64(p, n_records);                            // 24
    put_u64(p, token_base);                           // 32
    const uint32_t crc = dfly2_crc32(h.data(), size_t(p - h.data())); // 40
    put_u32(p, crc);
    return h;
}

bool write_at(FILE* f, uint64_t off, const void* data, size_t bytes) {
    return std::fseek(f, long(off), SEEK_SET) == 0 &&
           std::fwrite(data, 1, bytes, f) == bytes;
}

std::string shard_path(const std::string& dir, uint32_t index, const char* ext) {
    char name[64];
    std::snprintf(name, sizeof(name), "shard_%05u.%s", index, ext);
    return dir + "/" + name;
}

} // namespace

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

Dfly2ShardWriter::~Dfly2ShardWriter() {
    std::string err;
    close(err);
}

bool Dfly2ShardWriter::open(const std::string& dir, const Dfly2ExportConfig& cfg, std::string& err) {
    if (bin_) { err = "Dfly2ShardWriter already open"; return false; }
    if (cfg.hidden_size <= 0 || cfg.n_paired_layers <= 0 || cfg.n_paired_layers > 8 ||
        cfg.kv_heads <= 0 || cfg.head_dim <= 0 || cfg.topk <= 0 ||
        cfg.vocab_size <= 0 || cfg.tokens_per_shard == 0) {
        err = "Invalid Dfly2ExportConfig";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) { err = "Cannot create export dir: " + dir; return false; }

    cfg_ = cfg;
    dir_ = dir;
    fixed_buf_.resize(cfg_.fixed_record_bytes());

    // meta.json (matches docs/DFLY2_DISTILL_DESIGN.md §3.2 fields)
    const std::string meta_path = dir_ + "/meta.json";
    if (FILE* m = std::fopen(meta_path.c_str(), "w")) {
        std::fprintf(m,
            "{\n"
            "  \"format\": \"dfly2_teacher_export\",\n"
            "  \"version\": %u,\n"
            "  \"hidden_size\": %d,\n"
            "  \"paired_layers\": [%d",
            kDfly2FormatVersion, cfg_.hidden_size, cfg_.paired_layers[0]);
        for (int i = 1; i < cfg_.n_paired_layers; ++i)
            std::fprintf(m, ", %d", cfg_.paired_layers[i]);
        std::fprintf(m,
            "],\n"
            "  \"kv_heads\": %d,\n"
            "  \"head_dim\": %d,\n"
            "  \"topk\": %d,\n"
            "  \"indexer\": {\"tile\": %d, \"sink\": %d, \"topk_tiles\": %d, \"local\": %d},\n"
            "  \"vocab\": %d,\n"
            "  \"tokens_per_shard\": %u,\n"
            "  \"fixed_record_bytes\": %u,\n"
            "  \"sparse_layout\": \"per_paired_layer_cnt_i32\",\n"
            "  \"has_taps\": %s,\n"
            "  \"kv_int8_source\": %s",
            cfg_.kv_heads, cfg_.head_dim, cfg_.topk,
            cfg_.tile_size, cfg_.sink_tiles, cfg_.topk_tiles, cfg_.local_tiles,
            cfg_.vocab_size, cfg_.tokens_per_shard, cfg_.fixed_record_bytes(),
            cfg_.write_taps ? "true" : "false",
            cfg_.kv_int8_source ? "true" : "false");
        if (!cfg_.shared_head.head_source.empty()) {
            const auto& sh = cfg_.shared_head;
            std::fprintf(m,
                ",\n"
                "  \"shared_head\": {\n"
                "    \"file\": \"shared_head.safetensors\",\n"
                "    \"head_dtype\": \"%s\",\n"
                "    \"embed_dtype\": \"%s\",\n"
                "    \"head_source\": \"%s\",\n"
                "    \"embed_source\": \"%s\",\n"
                "    \"vocab_size\": %d,\n"
                "    \"hidden_size\": %d,\n"
                "    \"lm_head\": \"%s\",\n"
                "    \"embed_sha256\": \"%s\",\n"
                "    \"lm_head_sha256\": \"%s\"\n"
                "  }",
                sh.head_dtype.c_str(), sh.embed_dtype.c_str(),
                sh.head_source.c_str(), sh.embed_source.c_str(),
                sh.vocab_size, sh.hidden_size,
                sh.lm_head_tied ? "tied" : "untied",
                sh.embed_sha256.c_str(), sh.lm_head_sha256.c_str());
        }
        std::fprintf(m, "\n}\n");
        std::fclose(m);
    } else {
        err = "Cannot write meta.json in " + dir_;
        return false;
    }

    shard_index_ = 0;
    shards_finalized_ = 0;
    records_total_ = 0;
    return open_shard(0, err);
}

bool Dfly2ShardWriter::open_shard(uint32_t index, std::string& err) {
    shard_index_ = index;
    shard_records_ = 0;
    shard_var_bytes_ = 0;
    cur_offset_ = kDfly2HeaderBytes;

    const std::string bin_path = shard_path(dir_, index, "bin");
    const std::string idx_path = shard_path(dir_, index, "idx");
    bin_ = std::fopen(bin_path.c_str(), "wb+");
    idx_ = std::fopen(idx_path.c_str(), "wb+");
    if (!bin_ || !idx_) {
        err = "Cannot open shard files in " + dir_;
        if (bin_) { std::fclose(bin_); bin_ = nullptr; }
        if (idx_) { std::fclose(idx_); idx_ = nullptr; }
        return false;
    }
    const auto bh = make_bin_header(cfg_, index, 0, 0, records_total_);
    const auto ih = make_idx_header(index, 0, records_total_);
    if (!write_at(bin_, 0, bh.data(), bh.size()) ||
        !write_at(idx_, 0, ih.data(), ih.size())) {
        err = "Shard header write failed: " + bin_path;
        std::fclose(bin_); std::fclose(idx_);
        bin_ = idx_ = nullptr;
        return false;
    }
    return true;
}

bool Dfly2ShardWriter::append_record(const Dfly2Record& rec, std::string& err) {
    if (!bin_) { err = "Dfly2ShardWriter not open"; return false; }
    if (shard_records_ >= cfg_.tokens_per_shard) {
        if (!finalize_shard(err)) return false;
        ++shards_finalized_;
        if (!open_shard(shard_index_ + 1, err)) return false;
    }

    uint8_t flags = 0;
    if (rec.sparse_i32 && rec.sparse_n > 0) flags |= kDfly2FlagSparse;
    if (rec.kv_pairs)                          flags |= kDfly2FlagKV;
    if (rec.topk_ids && rec.topk_logits)       flags |= kDfly2FlagLogits;
    if (cfg_.write_taps && rec.taps)           flags |= kDfly2FlagTaps;
    if (cfg_.kv_int8_source)                   flags |= kDfly2FlagKVInt8;

    const int32_t sparse_n = (flags & kDfly2FlagSparse) ? rec.sparse_n : 0;
    const uint64_t rec_off = cur_offset_;
    const uint64_t rec_len = cfg_.fixed_record_bytes() + uint64_t(sparse_n) * 4;

    // Serialize the fixed part into fixed_buf_.
    uint8_t* p = fixed_buf_.data();
    std::memset(p, 0, fixed_buf_.size());
    put_i32(p, rec.token_id);
    put_i32(p, rec.position_id);
    *p++ = rec.anchor_flag;
    *p++ = flags;
    put_u16(p, 0);                                     // reserved
    const size_t h_bytes = size_t(cfg_.hidden_size) * 2;
    if (rec.final_hidden) std::memcpy(p, rec.final_hidden, h_bytes);
    p += h_bytes;
    const size_t kv_bytes = size_t(cfg_.kv_elems()) * 2;
    if (rec.kv_pairs) std::memcpy(p, rec.kv_pairs, kv_bytes);
    p += kv_bytes;
    put_i32(p, sparse_n ? int32_t(rec_off + cfg_.fixed_record_bytes()) : 0);
    put_i32(p, sparse_n);
    if (rec.topk_ids)    std::memcpy(p, rec.topk_ids,    size_t(cfg_.topk) * 4);
    p += size_t(cfg_.topk) * 4;
    if (rec.topk_logits) std::memcpy(p, rec.topk_logits, size_t(cfg_.topk) * 2);
    p += size_t(cfg_.topk) * 2;
    std::memcpy(p, &rec.residual_mass, 4); p += 4;
    if (cfg_.write_taps) {
        const size_t tp = size_t(cfg_.tap_elems()) * 2;
        if (rec.taps) std::memcpy(p, rec.taps, tp);
        p += tp;
    }

    if (!write_at(bin_, rec_off, fixed_buf_.data(), fixed_buf_.size()) ||
        (sparse_n && !write_at(bin_, rec_off + fixed_buf_.size(),
                               rec.sparse_i32, size_t(sparse_n) * 4))) {
        err = "Shard record write failed";
        return false;
    }
    const uint64_t idx_entry[2] = {rec_off, rec_len};
    if (!write_at(idx_, kDfly2HeaderBytes + shard_records_ * 16,
                  idx_entry, sizeof(idx_entry))) {
        err = "Shard index write failed";
        return false;
    }

    cur_offset_ += rec_len;
    shard_var_bytes_ += uint64_t(sparse_n) * 4;
    ++shard_records_;
    ++records_total_;
    return true;
}

bool Dfly2ShardWriter::finalize_shard(std::string& err) {
    if (!bin_) return true;
    const auto bh = make_bin_header(cfg_, shard_index_, shard_records_,
                                    shard_var_bytes_, records_total_ - shard_records_);
    const auto ih = make_idx_header(shard_index_, shard_records_,
                                    records_total_ - shard_records_);
    const bool ok = write_at(bin_, 0, bh.data(), bh.size()) &&
                    write_at(idx_, 0, ih.data(), ih.size()) &&
                    std::fflush(bin_) == 0 && std::fflush(idx_) == 0;
    std::fclose(bin_);
    std::fclose(idx_);
    bin_ = idx_ = nullptr;
    if (!ok) { err = "Shard header patch failed"; return false; }
    return true;
}

bool Dfly2ShardWriter::close(std::string& err) {
    if (!bin_ && !idx_) return true;
    if (!finalize_shard(err)) return false;
    ++shards_finalized_;
    return true;
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

Dfly2ShardReader::~Dfly2ShardReader() { close(); }

void Dfly2ShardReader::close() {
    if (f_) { std::fclose(f_); f_ = nullptr; }
    rec_off_.clear();
    rec_len_.clear();
    hdr_ = Dfly2ShardHeader{};
}

namespace {

bool read_exact(FILE* f, uint64_t off, void* dst, size_t bytes) {
    return std::fseek(f, long(off), SEEK_SET) == 0 &&
           std::fread(dst, 1, bytes, f) == bytes;
}

template <typename T>
T get_le(const uint8_t*& p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
}

} // namespace

bool Dfly2ShardReader::open(const std::string& bin_path, std::string& err) {
    close();
    f_ = std::fopen(bin_path.c_str(), "rb");
    if (!f_) { err = "Cannot open " + bin_path; return false; }

    uint8_t hb[kDfly2HeaderBytes];
    if (std::fread(hb, 1, sizeof(hb), f_) != sizeof(hb)) {
        err = "Short shard header: " + bin_path;
        close();
        return false;
    }
    if (std::memcmp(hb, kDfly2BinMagic, 8) != 0) {
        err = "Bad shard magic: " + bin_path;
        close();
        return false;
    }
    const uint8_t* p = hb + 8;
    const uint32_t version = get_le<uint32_t>(p);
    const uint32_t hsize   = get_le<uint32_t>(p);
    if (version != kDfly2FormatVersion || hsize != kDfly2HeaderBytes) {
        err = "Unsupported shard version/size: " + bin_path;
        close();
        return false;
    }
    auto& h = hdr_;
    h.hidden_size = get_le<uint32_t>(p);
    h.n_paired    = get_le<uint32_t>(p);
    for (int i = 0; i < 8; ++i) h.paired_layers[i] = get_le<int32_t>(p);
    h.kv_heads    = get_le<uint32_t>(p);
    h.head_dim    = get_le<uint32_t>(p);
    h.topk        = get_le<uint32_t>(p);
    h.tile_size   = get_le<uint32_t>(p);
    h.sink_tiles  = get_le<uint32_t>(p);
    h.topk_tiles  = get_le<uint32_t>(p);
    h.local_tiles = get_le<uint32_t>(p);
    h.flags       = get_le<uint32_t>(p);
    h.shard_index = get_le<uint32_t>(p);
    h.fixed_record_bytes = get_le<uint32_t>(p);
    h.n_records   = get_le<uint64_t>(p);
    h.var_bytes   = get_le<uint64_t>(p);
    h.token_base  = get_le<uint64_t>(p);
    h.vocab_size  = get_le<uint32_t>(p);
    const uint32_t crc = get_le<uint32_t>(p);
    if (crc != dfly2_crc32(hb, size_t(p - hb) - 4)) {
        err = "Shard header CRC mismatch: " + bin_path;
        close();
        return false;
    }
    if (h.n_paired == 0 || h.n_paired > 8 || h.hidden_size == 0 ||
        h.kv_heads == 0 || h.head_dim == 0 || h.topk == 0) {
        err = "Inconsistent shard header dims: " + bin_path;
        close();
        return false;
    }

    // Sibling .idx: same stem, different extension.
    std::string idx_path = bin_path;
    const auto dot = idx_path.rfind(".bin");
    if (dot == std::string::npos) {
        err = "Shard path must end in .bin: " + bin_path;
        close();
        return false;
    }
    idx_path.replace(dot, 4, ".idx");
    FILE* ix = std::fopen(idx_path.c_str(), "rb");
    if (!ix) { err = "Cannot open " + idx_path; close(); return false; }

    uint8_t ib[kDfly2HeaderBytes];
    if (std::fread(ib, 1, sizeof(ib), ix) != sizeof(ib) ||
        std::memcmp(ib, kDfly2IdxMagic, 8) != 0) {
        err = "Bad index magic: " + idx_path;
        std::fclose(ix); close(); return false;
    }
    const uint8_t* q = ib + 8;
    if (get_le<uint32_t>(q) != kDfly2FormatVersion ||
        get_le<uint32_t>(q) != kDfly2HeaderBytes ||
        get_le<uint32_t>(q) != h.shard_index ||
        get_le<uint32_t>(q) != 16u) {
        err = "Index header mismatch: " + idx_path;
        std::fclose(ix); close(); return false;
    }
    const uint64_t n_idx = get_le<uint64_t>(q);
    const uint64_t base  = get_le<uint64_t>(q);
    const uint32_t icrc  = get_le<uint32_t>(q);
    if (icrc != dfly2_crc32(ib, size_t(q - ib) - 4)) {
        err = "Index header CRC mismatch: " + idx_path;
        std::fclose(ix); close(); return false;
    }
    if (n_idx != h.n_records || base != h.token_base) {
        err = "Index/bin record-count mismatch: " + idx_path;
        std::fclose(ix); close(); return false;
    }

    rec_off_.resize(size_t(n_idx));
    rec_len_.resize(size_t(n_idx));
    if (n_idx) {
        std::vector<uint64_t> ent(size_t(n_idx) * 2);
        if (std::fread(ent.data(), 8, ent.size(), ix) != ent.size()) {
            err = "Short index table: " + idx_path;
            std::fclose(ix); close(); return false;
        }
        for (uint64_t i = 0; i < n_idx; ++i) {
            rec_off_[size_t(i)] = ent[size_t(i) * 2];
            rec_len_[size_t(i)] = ent[size_t(i) * 2 + 1];
            if (rec_off_[size_t(i)] < kDfly2HeaderBytes ||
                rec_len_[size_t(i)] < h.fixed_record_bytes) {
                err = "Corrupt index entry: " + idx_path;
                std::fclose(ix); close(); return false;
            }
        }
    }
    std::fclose(ix);

    // File-size sanity: last record must end inside the file.
    std::fseek(f_, 0, SEEK_END);
    const uint64_t fsz = uint64_t(std::ftell(f_));
    if (n_idx && rec_off_.back() + rec_len_.back() > fsz) {
        err = "Shard truncated: " + bin_path;
        close();
        return false;
    }
    return true;
}

bool Dfly2ShardReader::read_record(uint64_t i, Dfly2RecordData& out, std::string& err) {
    if (!f_) { err = "Dfly2ShardReader not open"; return false; }
    if (i >= hdr_.n_records) { err = "Record index out of range"; return false; }

    std::vector<uint8_t> buf((size_t(rec_len_[size_t(i)])));
    if (!read_exact(f_, rec_off_[size_t(i)], buf.data(), buf.size())) {
        err = "Record read failed";
        return false;
    }
    const uint8_t* p = buf.data();
    out.token_id    = get_le<int32_t>(p);
    out.position_id = get_le<int32_t>(p);
    out.anchor_flag = *p++;
    out.flags       = *p++;
    p += 2;  // reserved
    out.final_hidden.assign(reinterpret_cast<const uint16_t*>(p),
                            reinterpret_cast<const uint16_t*>(p) + hdr_.hidden_size);
    p += size_t(hdr_.hidden_size) * 2;
    const size_t kv_elems = size_t(hdr_.n_paired) * 2 * hdr_.kv_heads * hdr_.head_dim;
    out.kv_pairs.assign(reinterpret_cast<const uint16_t*>(p),
                        reinterpret_cast<const uint16_t*>(p) + kv_elems);
    p += kv_elems * 2;
    const int32_t sparse_off = get_le<int32_t>(p);
    const int32_t sparse_len = get_le<int32_t>(p);
    out.topk_ids.assign(reinterpret_cast<const int32_t*>(p),
                        reinterpret_cast<const int32_t*>(p) + hdr_.topk);
    p += size_t(hdr_.topk) * 4;
    out.topk_logits.assign(reinterpret_cast<const uint16_t*>(p),
                           reinterpret_cast<const uint16_t*>(p) + hdr_.topk);
    p += size_t(hdr_.topk) * 2;
    out.residual_mass = get_le<float>(p);
    out.taps.clear();
    if (hdr_.flags & 1u) {  // has_taps layout column in the header
        const size_t tp = size_t(hdr_.hidden_size) * 5;
        out.taps.assign(reinterpret_cast<const uint16_t*>(p),
                        reinterpret_cast<const uint16_t*>(p) + tp);
        p += tp * 2;
    }
    if (size_t(p - buf.data()) != hdr_.fixed_record_bytes) {
        err = "Record fixed-size mismatch";
        return false;
    }
    out.sparse.clear();
    if (sparse_len > 0) {
        const uint8_t* sp = buf.data() + hdr_.fixed_record_bytes;
        if (sparse_off != int32_t(rec_off_[size_t(i)] + hdr_.fixed_record_bytes) ||
            size_t(sparse_len) * 4 + hdr_.fixed_record_bytes != buf.size()) {
            err = "Record sparse region mismatch";
            return false;
        }
        out.sparse.assign(reinterpret_cast<const int32_t*>(sp),
                          reinterpret_cast<const int32_t*>(sp) + sparse_len);
    }
    return true;
}

bool Dfly2ShardReader::decode_sparse(const Dfly2RecordData& rec, int n_paired,
                                     std::vector<std::vector<int32_t>>& out_lists) {
    out_lists.assign(size_t(n_paired), {});
    if (rec.sparse.empty()) return true;
    if (n_paired <= 0 || rec.sparse.size() < size_t(n_paired)) return false;
    size_t at = 0;
    std::vector<int> cnts((size_t(n_paired)));
    int64_t total = 0;
    for (int i = 0; i < n_paired; ++i) {
        cnts[size_t(i)] = rec.sparse[at++];
        if (cnts[size_t(i)] < 0) return false;
        total += cnts[size_t(i)];
    }
    if (at + size_t(total) != rec.sparse.size()) return false;
    for (int i = 0; i < n_paired; ++i) {
        const int c = cnts[size_t(i)];
        out_lists[size_t(i)].assign(rec.sparse.begin() + long(at),
                                    rec.sparse.begin() + long(at + c));
        at += size_t(c);
    }
    return true;
}

} // namespace uka
