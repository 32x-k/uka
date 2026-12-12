// MIX1 v1 container, MAD trellis (mix.mad1 / mix.madg), and 16x128 iqr_tile
// layout specification based on MistVVK/llm-weight-tools (0BSD).

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace uka::mix {

inline constexpr uint32_t MIX_MAGIC = 0x3158494Du;
inline constexpr uint32_t MIX_VERSION = 1;
inline constexpr size_t BLOCK_K = 128;
inline constexpr size_t MAX_RANK = 6;
inline constexpr size_t MAX_PLANES = 8;
inline constexpr unsigned MAX_STATE_BITS = 16;
inline constexpr uint32_t MAD_A = 0x00B5297Bu;
inline constexpr uint32_t MAD_B = 0x2545F491u;

enum class DType : uint32_t {
    f32 = 1, f16 = 2, bf16 = 3, i8 = 8, u8 = 9, i16 = 10, i32 = 11,
    i64 = 12, u32 = 13, boolean = 14, u2 = 20, u3 = 24, u4 = 19,
    u5 = 26, u6 = 28, u7 = 30,
};

constexpr unsigned dtype_bits(DType dtype) {
    switch (dtype) {
    case DType::u2: return 2;
    case DType::u3: return 3;
    case DType::u4: return 4;
    case DType::u5: return 5;
    case DType::u6: return 6;
    case DType::u7: return 7;
    case DType::i8: case DType::u8: case DType::boolean: return 8;
    case DType::f16: case DType::bf16: case DType::i16: return 16;
    case DType::f32: case DType::i32: case DType::u32: return 32;
    case DType::i64: return 64;
    }
    return 0;
}

// ABI layout declarations. The reader loads each scalar explicitly as little-endian.
struct MixSection {
    uint64_t offset, count;
};
static_assert(sizeof(MixSection) == 16 && std::is_standard_layout_v<MixSection> && std::is_trivial_v<MixSection>);
static_assert(offsetof(MixSection, offset) == 0);
static_assert(offsetof(MixSection, count) == 8);

struct MixHeader {
    uint32_t magic, version;
    uint64_t file_bytes, arch_id, model_name, quant, recipe, created_by;
    MixSection str, meta, dir, plane, enc, vocab, prof, data;
    uint64_t reserved[8];
};
static_assert(sizeof(MixHeader) == 248 && std::is_standard_layout_v<MixHeader> && std::is_trivial_v<MixHeader>);
static_assert(offsetof(MixHeader, magic) == 0);
static_assert(offsetof(MixHeader, version) == 4);
static_assert(offsetof(MixHeader, file_bytes) == 8);
static_assert(offsetof(MixHeader, arch_id) == 16);
static_assert(offsetof(MixHeader, model_name) == 24);
static_assert(offsetof(MixHeader, quant) == 32);
static_assert(offsetof(MixHeader, recipe) == 40);
static_assert(offsetof(MixHeader, created_by) == 48);
static_assert(offsetof(MixHeader, str) == 56);
static_assert(offsetof(MixHeader, meta) == 72);
static_assert(offsetof(MixHeader, dir) == 88);
static_assert(offsetof(MixHeader, plane) == 104);
static_assert(offsetof(MixHeader, enc) == 120);
static_assert(offsetof(MixHeader, vocab) == 136);
static_assert(offsetof(MixHeader, prof) == 152);
static_assert(offsetof(MixHeader, data) == 168);
static_assert(offsetof(MixHeader, reserved) == 184);

struct MixMetaKv {
    uint64_t key;
    uint32_t type, reserved;
    uint64_t value;
};
static_assert(sizeof(MixMetaKv) == 24 && std::is_standard_layout_v<MixMetaKv> && std::is_trivial_v<MixMetaKv>);
static_assert(offsetof(MixMetaKv, key) == 0);
static_assert(offsetof(MixMetaKv, type) == 8);
static_assert(offsetof(MixMetaKv, reserved) == 12);
static_assert(offsetof(MixMetaKv, value) == 16);

struct MixDirEntry {
    uint64_t name, quant, origin;
    uint32_t encoding, rank;
    int64_t shape[6];
    int32_t layer, expert, slot;
    uint32_t n_planes;
    uint64_t plane_first, offset, bytes, reserved[2];
};
static_assert(sizeof(MixDirEntry) == 136 && std::is_standard_layout_v<MixDirEntry> && std::is_trivial_v<MixDirEntry>);
static_assert(offsetof(MixDirEntry, name) == 0);
static_assert(offsetof(MixDirEntry, quant) == 8);
static_assert(offsetof(MixDirEntry, origin) == 16);
static_assert(offsetof(MixDirEntry, encoding) == 24);
static_assert(offsetof(MixDirEntry, rank) == 28);
static_assert(offsetof(MixDirEntry, shape) == 32);
static_assert(offsetof(MixDirEntry, layer) == 80);
static_assert(offsetof(MixDirEntry, expert) == 84);
static_assert(offsetof(MixDirEntry, slot) == 88);
static_assert(offsetof(MixDirEntry, n_planes) == 92);
static_assert(offsetof(MixDirEntry, plane_first) == 96);
static_assert(offsetof(MixDirEntry, offset) == 104);
static_assert(offsetof(MixDirEntry, bytes) == 112);
static_assert(offsetof(MixDirEntry, reserved) == 120);

struct MixPlane {
    uint64_t offset, bytes;
};
static_assert(sizeof(MixPlane) == 16 && std::is_standard_layout_v<MixPlane> && std::is_trivial_v<MixPlane>);
static_assert(offsetof(MixPlane, offset) == 0);
static_assert(offsetof(MixPlane, bytes) == 8);

struct MixEncPlane {
    char role[24];
    uint32_t dtype, kind;
    int64_t block[2], extent[2];
};
static_assert(sizeof(MixEncPlane) == 64 && std::is_standard_layout_v<MixEncPlane> && std::is_trivial_v<MixEncPlane>);
static_assert(offsetof(MixEncPlane, role) == 0);
static_assert(offsetof(MixEncPlane, dtype) == 24);
static_assert(offsetof(MixEncPlane, kind) == 28);
static_assert(offsetof(MixEncPlane, block) == 32);
static_assert(offsetof(MixEncPlane, extent) == 48);

struct MixEncoding {
    char scheme[24], transform[24];
    int32_t n_planes, reserved;
    MixEncPlane planes[8];
};
static_assert(sizeof(MixEncoding) == 568 && std::is_standard_layout_v<MixEncoding> && std::is_trivial_v<MixEncoding>);
static_assert(offsetof(MixEncoding, scheme) == 0);
static_assert(offsetof(MixEncoding, transform) == 24);
static_assert(offsetof(MixEncoding, n_planes) == 48);
static_assert(offsetof(MixEncoding, reserved) == 52);
static_assert(offsetof(MixEncoding, planes) == 56);

struct MixVocabHeader {
    uint32_t kind, n_tokens, n_merges, n_steps;
    uint64_t tok_text, tok_score, tok_type, merge, step;
    int32_t bos, eos, eot, pad_id, unk, sep;
    uint32_t add_bos, add_eos;
    uint64_t chat_template, flags, reserved[3];
};
static_assert(sizeof(MixVocabHeader) == 128 && std::is_standard_layout_v<MixVocabHeader> && std::is_trivial_v<MixVocabHeader>);
static_assert(offsetof(MixVocabHeader, kind) == 0);
static_assert(offsetof(MixVocabHeader, n_tokens) == 4);
static_assert(offsetof(MixVocabHeader, n_merges) == 8);
static_assert(offsetof(MixVocabHeader, n_steps) == 12);
static_assert(offsetof(MixVocabHeader, tok_text) == 16);
static_assert(offsetof(MixVocabHeader, tok_score) == 24);
static_assert(offsetof(MixVocabHeader, tok_type) == 32);
static_assert(offsetof(MixVocabHeader, merge) == 40);
static_assert(offsetof(MixVocabHeader, step) == 48);
static_assert(offsetof(MixVocabHeader, bos) == 56);
static_assert(offsetof(MixVocabHeader, eos) == 60);
static_assert(offsetof(MixVocabHeader, eot) == 64);
static_assert(offsetof(MixVocabHeader, pad_id) == 68);
static_assert(offsetof(MixVocabHeader, unk) == 72);
static_assert(offsetof(MixVocabHeader, sep) == 76);
static_assert(offsetof(MixVocabHeader, add_bos) == 80);
static_assert(offsetof(MixVocabHeader, add_eos) == 84);
static_assert(offsetof(MixVocabHeader, chat_template) == 88);
static_assert(offsetof(MixVocabHeader, flags) == 96);
static_assert(offsetof(MixVocabHeader, reserved) == 104);

struct MixVocabStep {
    uint32_t kind, flags;
    uint64_t arg0, arg1;
    int64_t iarg;
};
static_assert(sizeof(MixVocabStep) == 32 && std::is_standard_layout_v<MixVocabStep> && std::is_trivial_v<MixVocabStep>);
static_assert(offsetof(MixVocabStep, kind) == 0);
static_assert(offsetof(MixVocabStep, flags) == 4);
static_assert(offsetof(MixVocabStep, arg0) == 8);
static_assert(offsetof(MixVocabStep, arg1) == 16);
static_assert(offsetof(MixVocabStep, iarg) == 24);

struct MixProfileRec {
    int32_t layer, expert;
    float share;
    uint32_t reserved;
};
static_assert(sizeof(MixProfileRec) == 16 && std::is_standard_layout_v<MixProfileRec> && std::is_trivial_v<MixProfileRec>);
static_assert(offsetof(MixProfileRec, layer) == 0);
static_assert(offsetof(MixProfileRec, expert) == 4);
static_assert(offsetof(MixProfileRec, share) == 8);
static_assert(offsetof(MixProfileRec, reserved) == 12);

} // namespace uka::mix
