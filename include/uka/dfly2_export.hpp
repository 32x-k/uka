#pragma once
// DFly2 Teacher Export — append-only NVMe shard writer/reader (P1, host-only).
//
// Implements the record/shard format specified in docs/DFLY2_DISTILL_DESIGN.md §3:
//   teacher_export/
//     meta.json          # version, H, paired_layers, topk, indexer, vocab
//     shard_00000.bin    # 65536 tokens/shard, append-only, mmap-friendly
//     shard_00000.idx    # 256B header + per-token (offset,length) table
//
// Per-token record (~11.4 KiB fixed + variable sparse region; the design doc's
// "12,288 B" kv_pairs column counts fp16 [3*2*2*256] = 6,144 B twice — the shape
// and dtype are authoritative):
//   token_id i32 | position_id i32 | anchor_flag u8 | flags u8 | reserved u16
//   final_hidden   fp16[H]
//   kv_pairs       fp16[n_paired * 2 * kv_heads * head_dim]   ([pair][k|v][head][hd])
//   sparse_off i32 | sparse_len i32        (absolute .bin offset + i32 count)
//   teacher_topk_id    i32[topk]
//   teacher_topk_logit fp16[topk]
//   teacher_residual_mass f32
//   taps           fp16[5*H]              (only when Config::write_taps)
//
// sparse variable region (written when the sparse indexer actually ran; the
// paired QSA layers each produce their own tile selection in uka, so the region
// is stored per paired layer — "per_paired_layer_cnt" layout):
//   i32 cnt[0..n_paired) then cnt_0 ids, cnt_1 ids, ... (tile ids, loader expands
//   tile*32+j and filters positions <= anchor_pos). sparse_len == 0 marks a
//   dense/no-indexer record.
//
// All integers little-endian, IEEE-754 fp16/fp32 payloads. This file is
// deliberately free of HIP types so the writer/reader and the round-trip test
// compile as plain host C++.

#include "uka/quant.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace uka {

// IEEE-754 half <-> float (round-to-nearest-even), portable host implementation.
inline uint16_t dfly2_f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int source_exp = int((x >> 23) & 0xFF);
    int exp = source_exp - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (source_exp == 255) return uint16_t(sign | (mant ? 0x7E00u : 0x7C00u));
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t rounded = mant >> shift;
        const uint32_t remainder = mant & ((1u << shift) - 1);
        const uint32_t halfway = 1u << (shift - 1);
        if (remainder > halfway || (remainder == halfway && (rounded & 1))) ++rounded;
        return uint16_t(sign | rounded);
    }
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    uint32_t bits = (uint32_t(exp) << 10) | (mant >> 13);
    const uint32_t remainder = mant & 0x1FFFu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (bits & 1))) ++bits;
    return uint16_t(sign | bits);
}

inline float dfly2_f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) { x = sign; }
        else {
            exp = 1;
            while (!(mant & 0x400u)) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// CRC-32 (IEEE 802.3, poly 0xEDB88320) over a byte span.
uint32_t dfly2_crc32(const void* data, size_t bytes);

// Top-K extraction + residual softmax mass over a logits row.
// ids_out/vals_out receive the k largest raw logits (descending); residual_out
// = 1 - sum(softmax over the full row restricted to the top-k set).
void dfly2_topk_residual(const float* logits, int n, int k,
                         int32_t* ids_out, float* vals_out, float* residual_out);

// Encodes the per-paired-layer sparse tile lists into the wire layout
// [cnt_0..cnt_{n_lists-1}] followed by each list's ids. Returns the total i32
// count written (0 when every list is empty => caller stores sparse_len = 0).
int dfly2_encode_sparse(int32_t* out, int n_lists,
                        const int32_t* const* lists, const int* cnts);

constexpr char     kDfly2BinMagic[8] = {'D','F','L','Y','2','S','H','D'};
constexpr char     kDfly2IdxMagic[8] = {'D','F','L','Y','2','I','D','X'};
constexpr uint32_t kDfly2FormatVersion = 1;
constexpr uint32_t kDfly2HeaderBytes   = 256;

// On-disk record flag bits.
constexpr uint8_t kDfly2FlagSparse  = 1u << 0;
constexpr uint8_t kDfly2FlagKV      = 1u << 1;
constexpr uint8_t kDfly2FlagLogits  = 1u << 2;
constexpr uint8_t kDfly2FlagTaps    = 1u << 3;
constexpr uint8_t kDfly2FlagKVInt8  = 1u << 4;  // source cache was INT8 (dequantized to fp16)

// ---- Shared embed/LM-head export (shared_head.safetensors) ----
//
// The distillation student shares the target's frozen token embedding and LM
// head; teacher_topk_logits are only meaningful when the student's head weights
// are numerically identical to the ones that produced them. `head_source`
// records which weight source inference used ("exl3" for the EXL3 checkpoint,
// "gguf_q8"/"gguf_f16"/... for the GGUF tensor types); `lm_head_tied` marks
// models where output.weight is absent and token_embd serves as the LM head.
struct Dfly2SharedHeadInfo {
    int32_t vocab_size  = 0;
    int32_t hidden_size = 0;
    bool    lm_head_tied = false;
    std::string head_dtype;      // safetensors dtype of lm_head.weight ("F16"|"BF16")
    std::string embed_dtype;     // safetensors dtype of embed_tokens.weight
    std::string head_source;     // "exl3" | "gguf_q8" | "gguf_f16" | ...
    std::string embed_source;
    std::string embed_sha256;    // hex sha256 of the serialized payload bytes
    std::string lm_head_sha256;
};

// Host dequantize of a row-major [rows, cols] weight tensor into the target
// safetensors element type, mirroring the device GEMV/GEMM dequantization
// semantics (Q8_0/UKA_Q8: q * fp16(d) per 32-block; Q5_1: d*code + m;
// Q4_K/Q5_K: d*sc*code - dmin*m per 32-elem sub-block). For F16/BF16/F32
// sources the values pass through (with dtype conversion when needed), so
// serialized fp16/bf16 elements equal the inference-time weights.
// `src` uses the TensorType layout; UKA_Q8 is the repacked [rows,cols] int8
// qs plane followed by a [rows, cols/32] fp16 scale plane. `dst` receives
// rows*cols uint16 elements (fp16 bits when bf16_out=false, bf16 otherwise).
bool dfly2_dequantize_to_u16(TensorType type, const void* src,
                             int64_t rows, int64_t cols,
                             bool bf16_out, uint16_t* dst, std::string& err);

// SHA-256 hex digest (64 chars + NUL) of a byte span.
bool dfly2_sha256_hex(const void* data, size_t bytes, char out_hex[65]);

// One tensor entry inside shared_head.safetensors. `data` must already be in
// the serialized `dtype` ("F16" or "BF16", 2 bytes/element), laid out
// row-major [vocab, hidden].
struct Dfly2HeadTensor {
    const char*     name;
    const uint16_t* data;
    const char*     dtype;
};

// Writes <dir>/shared_head.safetensors: u64 LE header length + JSON header
// (one entry per tensor plus a __metadata__ block carrying the provenance
// fields of `info`) + the raw payloads in array order. Fills
// info.{embed,lm_head}_sha256 with the payload digests on success.
bool dfly2_write_shared_head(const std::string& dir,
                             const Dfly2HeadTensor* tensors, int n_tensors,
                             Dfly2SharedHeadInfo& info,
                             std::string& err);

struct Dfly2ExportConfig {
    int      hidden_size     = 2560;
    int      n_paired_layers = 3;
    int32_t  paired_layers[8] = {15, 31, 47, -1, -1, -1, -1, -1};
    int      kv_heads        = 2;
    int      head_dim        = 256;
    int      topk            = 64;
    int      tile_size       = 32;   // indexer tile = 32 tokens (8 pooled keys)
    int      sink_tiles      = 8;
    int      topk_tiles      = 64;   // indexer_top_k / tile_size
    int      local_tiles     = 32;
    int      vocab_size      = 248320;
    uint32_t tokens_per_shard = 65536;
    bool     write_taps      = false;  // optional fp16[5*H] DFlash2-style taps
    bool     kv_int8_source  = false;  // records still store dequantized fp16

    // Companion shared_head.safetensors provenance, recorded as a
    // "shared_head" object in meta.json when head_source is non-empty.
    Dfly2SharedHeadInfo shared_head;

    int kv_elems() const { return n_paired_layers * 2 * kv_heads * head_dim; }
    int tap_elems() const { return 5 * hidden_size; }
    uint32_t fixed_record_bytes() const {
        return uint32_t(12 + size_t(hidden_size) * 2 + size_t(kv_elems()) * 2 +
                        8 + size_t(topk) * 4 + size_t(topk) * 2 + 4 +
                        (write_taps ? size_t(tap_elems()) * 2 : 0));
    }
};

// Writer-side input record. Null payload pointers serialize as zero-filled
// fields (with the matching flag bit cleared).
struct Dfly2Record {
    int32_t  token_id      = 0;
    int32_t  position_id   = 0;
    uint8_t  anchor_flag   = 0;
    const uint16_t* final_hidden = nullptr;  // [H] fp16 bits
    const uint16_t* kv_pairs     = nullptr;  // [n_paired*2*kv_heads*hd] fp16 bits
    const int32_t*  sparse_i32   = nullptr;  // pre-encoded var region
    int32_t  sparse_n      = 0;
    const int32_t*  topk_ids    = nullptr;   // [topk]
    const uint16_t* topk_logits = nullptr;   // [topk] fp16 bits
    float    residual_mass = 0.0f;
    const uint16_t* taps         = nullptr;  // [5*H] when write_taps
};

class Dfly2ShardWriter {
public:
    Dfly2ShardWriter() = default;
    ~Dfly2ShardWriter();
    Dfly2ShardWriter(const Dfly2ShardWriter&) = delete;
    Dfly2ShardWriter& operator=(const Dfly2ShardWriter&) = delete;

    // Creates `dir` (+meta.json) and opens shard_00000.{bin,idx}.
    bool open(const std::string& dir, const Dfly2ExportConfig& cfg, std::string& err);
    // Appends one record; rotates to shard_%05d when tokens_per_shard is hit.
    bool append_record(const Dfly2Record& rec, std::string& err);
    // Patches record counts + checksums into the open shard headers and closes.
    bool close(std::string& err);

    uint64_t records_written() const { return records_total_; }
    uint32_t shard_count() const { return shards_finalized_ + (bin_ ? 1u : 0u); }
    bool     is_open() const { return bin_ != nullptr; }
    const Dfly2ExportConfig& config() const { return cfg_; }
    const std::string& dir() const { return dir_; }

private:
    bool open_shard(uint32_t index, std::string& err);
    bool finalize_shard(std::string& err);

    Dfly2ExportConfig cfg_{};
    std::string  dir_;
    FILE*        bin_ = nullptr;
    FILE*        idx_ = nullptr;
    uint32_t     shard_index_   = 0;
    uint32_t     shards_finalized_ = 0;
    uint64_t     records_total_ = 0;
    uint64_t     shard_records_ = 0;
    uint64_t     shard_var_bytes_ = 0;
    uint64_t     cur_offset_    = kDfly2HeaderBytes;
    std::vector<uint8_t> fixed_buf_;
};

// Read-side record with owned storage.
struct Dfly2RecordData {
    int32_t token_id = 0, position_id = 0;
    uint8_t anchor_flag = 0, flags = 0;
    std::vector<uint16_t> final_hidden;
    std::vector<uint16_t> kv_pairs;
    std::vector<int32_t>  sparse;      // raw var-region i32s
    std::vector<int32_t>  topk_ids;
    std::vector<uint16_t> topk_logits;
    float    residual_mass = 0.0f;
    std::vector<uint16_t> taps;
};

// Header fields mirrored for readers (validated magic/version/crc on open).
struct Dfly2ShardHeader {
    uint32_t version = 0, hidden_size = 0, n_paired = 0;
    int32_t  paired_layers[8] = {};
    uint32_t kv_heads = 0, head_dim = 0, topk = 0;
    uint32_t tile_size = 0, sink_tiles = 0, topk_tiles = 0, local_tiles = 0;
    uint32_t flags = 0, shard_index = 0, fixed_record_bytes = 0;
    uint64_t n_records = 0, var_bytes = 0, token_base = 0;
    uint32_t vocab_size = 0;
};

class Dfly2ShardReader {
public:
    Dfly2ShardReader() = default;
    ~Dfly2ShardReader();
    Dfly2ShardReader(const Dfly2ShardReader&) = delete;
    Dfly2ShardReader& operator=(const Dfly2ShardReader&) = delete;

    // Opens shard_XXXXX.bin, validates header magic/version/CRC, and loads the
    // sibling .idx offset table (consistency-checked against the .bin header).
    bool open(const std::string& bin_path, std::string& err);
    void close();

    const Dfly2ShardHeader& header() const { return hdr_; }
    uint64_t record_count() const { return hdr_.n_records; }
    bool is_open() const { return f_ != nullptr; }

    // Reads record `i` (fixed part + sparse var region) into `out`.
    bool read_record(uint64_t i, Dfly2RecordData& out, std::string& err);

    // Decodes the wire sparse region into per-paired-layer tile-id lists.
    // Returns false when the region is malformed for the header's n_paired.
    static bool decode_sparse(const Dfly2RecordData& rec, int n_paired,
                              std::vector<std::vector<int32_t>>& out_lists);

private:
    FILE* f_ = nullptr;
    Dfly2ShardHeader hdr_{};
    std::vector<uint64_t> rec_off_;
    std::vector<uint64_t> rec_len_;
};

} // namespace uka
