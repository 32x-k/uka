// MIX1 v1 container, MAD trellis (mix.mad1 / mix.madg), and 16x128 iqr_tile
// layout specification based on MistVVK/llm-weight-tools (0BSD).

#pragma once

#include "uka/mix_reader.hpp"

#include <algorithm>
#include <bit>
#include <fstream>
#include <source_location>
#include <unistd.h>

namespace uka::mix::test {

using namespace uka::mix;
using Buffer = std::vector<uint8_t>;

inline void check(bool pass, std::string_view message, std::source_location loc = std::source_location::current()) {
    if (!pass)
        throw std::runtime_error(std::to_string(loc.line()) + ": " + std::string(message));
}

template<class T>
void put(Buffer& out, size_t off, T value) {
    using U = std::conditional_t<sizeof(T) == 8, uint64_t,
              std::conditional_t<sizeof(T) == 4, uint32_t,
              std::conditional_t<sizeof(T) == 2, uint16_t, uint8_t>>>;
    const auto bits = std::bit_cast<U>(value);
    for (size_t i = 0; i < sizeof(T); ++i)
        out.at(off + i) = uint8_t(bits >> (8 * i));
}

template<class T>
void append(Buffer& out, T value) {
    const auto off = out.size();
    out.resize(off + sizeof(T));
    put(out, off, value);
}

inline void fixed(Buffer& out, size_t off, std::string_view text) {
    std::ranges::copy(text, out.begin() + off);
}

inline size_t align(Buffer& out, size_t boundary) {
    out.resize((out.size() + boundary - 1) / boundary * boundary);
    return out.size();
}

struct TempFile {
    char path[sizeof("mix-test-XXXXXX")] = "mix-test-XXXXXX";
    TempFile() {
        const int fd = ::mkstemp(path);
        check(fd >= 0, "mkstemp");
        ::close(fd);
    }
    ~TempFile() { ::unlink(path); }

    void write(Bytes bytes) const {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        f.close();
        check(bool(f), "write MIX1 fixture");
    }
};

inline uint32_t scramble(uint32_t v) {
    v ^= v >> 16;
    v *= 0x7feb352d;
    v ^= v >> 15;
    v *= 0x846ca68b;
    return v ^ (v >> 16);
}

inline Buffer make_codes(size_t rows, size_t cols, unsigned bits) {
    Buffer out(rows * cols * bits / 8);
    for (size_t i = 0; i < rows * cols; ++i) {
        const uint32_t code = scramble(uint32_t(i)) & ((1u << bits) - 1);
        const auto bit = i * bits;
        out[bit / 8] |= uint8_t(code << (bit % 8));
        if (bit % 8 + bits > 8)
            out[bit / 8 + 1] |= uint8_t(code >> (8 - bit % 8));
    }
    return out;
}

struct Desc {
    std::string_view role;
    DType dtype;
    int64_t b0, b1, e0 = 0, e1 = 0;
    bool operator==(const Desc&) const = default;
};

struct Tensor {
    std::string_view name, scheme, transform;
    std::vector<int64_t> shape;
    int32_t layer, expert = -1, slot = -1;
    std::vector<Desc> descriptors;
    std::vector<Buffer> payloads;

    void plane(Desc desc, Buffer bytes) {
        descriptors.push_back(desc);
        payloads.push_back(std::move(bytes));
    }
};

inline std::vector<Tensor> tensors() {
    std::vector<Tensor> all;
    Tensor bf16{"a.bf16", "plain", "", {2, 1, 3}, -1, -1, -1, {}, {}};
    Buffer raw;
    for (uint16_t bits : {0x3f80, 0x8000, 0xbf80, 0x0001, 0x7f80, 0x7fc1})
        append(raw, bits);
    bf16.plane({"codes", DType::bf16, 1, 1}, std::move(raw));
    all.push_back(std::move(bf16));

    Tensor f32{"b.f32", "plain", "", {2}, -1, -1, -1, {}, {}};
    f32.plane({"codes", DType::f32, 1, 1}, {0, 0, 0x80, 0x3f, 0, 0, 0, 0x80});
    all.push_back(std::move(f32));

    for (int32_t layer : {-1, 0}) {
        Tensor e{layer < 0 ? "c.i8" : "i8.rotated", "i8", layer < 0 ? "" : "fwht128",
                 {3, 256}, layer, -1, -1, {}, {}};
        Buffer codes(3 * 256), scales;
        for (size_t i = 0; i < codes.size(); ++i)
            codes[i] = uint8_t(int(scramble(uint32_t(i)) % 255) - 127);
        for (uint16_t bits : {0x3dcd, 0x3c01, 0x8000, 0x0001, 0x3901, 0})
            append(scales, bits);
        e.plane({"codes", DType::i8, 1, 1}, std::move(codes));
        e.plane({"scale", DType::bf16, 1, 128}, std::move(scales));
        all.push_back(std::move(e));
    }

    constexpr DType code_types[]{DType::u2, DType::u3, DType::u4, DType::u5, DType::u6, DType::u7};
    constexpr std::string_view names[]{"u2", "u3", "u4", "u5", "u6", "g2", "g4"};
    for (size_t i = 0; i < std::size(names); ++i) {
        const int64_t lanes = i < 5 ? 1 : i == 5 ? 2 : 4;
        const unsigned bits = i < 5 ? unsigned(i + 2) : i == 5 ? 3 : 7;
        const int64_t state = i == 0 ? 15 : i == 5 ? 11 : i == 6 ? 14 : 16;
        const bool expert = i == 0 || i >= 5;
        const int64_t run = expert || i == 1 || i == 2 ? 256 : 16;
        const int64_t rows = i == 1 ? 512 : run == 256 ? 256 : 32;
        const int64_t cols = 256;
        Tensor e{names[i], lanes == 1 ? "mix.mad1" : "mix.madg", "fwht128", {rows, cols},
                 int32_t(i + 1), expert ? int32_t(i + 11) : -1, expert ? int32_t(i % 2) : -1, {}, {}};
        e.plane({"codes", code_types[bits - 2], lanes, 1}, make_codes(rows / lanes, cols, bits));
        Buffer constants, scales;
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            append(constants, MAD_A + 4 * lane);
            append(constants, MAD_B + 35791 * lane);
        }
        e.plane({"trellis.madg", DType::u32, run, state, lanes, 2}, std::move(constants));
        if (i == 2) {
            for (int64_t j = 0; j < rows * 2; ++j)
                append(scales, uint16_t(0x3c01 + j));
            e.plane({"scale", DType::bf16, 1, 128}, std::move(scales));
        } else {
            for (int64_t j = 0; j < rows; ++j)
                append(scales, j ? 0.001f * float(j) : -0.0f);
            e.plane({"scale", DType::f32, 1, 0}, std::move(scales));
        }
        if (i == 1) {
            Buffer columns;
            append(columns, 0.75f);
            append(columns, 1.15f);
            e.plane({"scale.col", DType::f32, 0, 128}, std::move(columns));
        }
        all.push_back(std::move(e));
    }
    return all;
}

struct Fixture {
    Buffer file;
    std::map<std::string_view, uint64_t> strings;
    std::vector<size_t> entries, encodings;
    std::vector<std::vector<size_t>> planes;
    size_t meta_off, dir_off, plane_off, enc_off, vocab_off, prof_off, data_off;
    size_t token_text, score, type, merge, step;

    explicit Fixture(const std::vector<Tensor>& all = tensors(), bool qwen4 = false);
};

inline Fixture::Fixture(const std::vector<Tensor>& all, bool qwen4) : file(248) {
    auto str = [&](std::string_view s) {
        if (strings.contains(s))
            return;
        strings.emplace(s, file.size() - 248);
        file.insert(file.end(), s.begin(), s.end());
        file.push_back(0);
    };
    for (auto s : {"", qwen4 ? "qwen4exp" : "arch", "model", "quant", "recipe", "created",
                   "a.int", "b.str", "c.f64", "value", "a", qwen4 ? "b" : "é",
                   "{{ messages }}", "regex"})
        str(s);
    for (const auto& e : all)
        str(e.name);

    auto section = [&](size_t id, size_t off, size_t count) {
        put(file, 56 + 16 * id, uint64_t(off));
        put(file, 64 + 16 * id, uint64_t(count));
    };
    section(0, 248, file.size() - 248);
    put(file, 0, MIX_MAGIC);
    put(file, 4, MIX_VERSION);
    size_t off = 16;
    for (auto s : {qwen4 ? "qwen4exp" : "arch", "model", "quant", "recipe", "created"}) {
        put(file, off, strings.at(s));
        off += 8;
    }
    meta_off = align(file, 8);
    const auto kv = [&](std::string_view key, uint32_t type, auto value) {
        append(file, strings.at(key));
        append(file, type);
        append(file, uint32_t(0));
        append(file, value);
    };
    kv("a.int", 1, int64_t(-123));
    kv("b.str", 2, strings.at("value"));
    kv("c.f64", 100, 0.25);
    section(1, meta_off, 3);

    dir_off = align(file, 8);
    file.resize(dir_off + all.size() * 136);
    section(2, dir_off, all.size());
    plane_off = align(file, 8);
    size_t plane_count = 0;
    for (const auto& e : all)
        plane_count += e.payloads.size();
    file.resize(plane_off + plane_count * 16);
    section(3, plane_off, plane_count);

    enc_off = align(file, 8);
    std::vector<const Tensor*> descriptors;
    for (const auto& e : all) {
        const auto existing = std::ranges::find_if(descriptors, [&](const Tensor* other) {
            return other->scheme == e.scheme && other->transform == e.transform &&
                   other->descriptors == e.descriptors;
        });
        if (existing != descriptors.end()) {
            encodings.push_back(enc_off + (existing - descriptors.begin()) * 568);
            continue;
        }
        const auto base = file.size();
        file.resize(base + 568);
        descriptors.push_back(&e);
        encodings.push_back(base);
        fixed(file, base, e.scheme);
        fixed(file, base + 24, e.transform);
        put(file, base + 48, uint32_t(e.descriptors.size()));
        size_t p = base + 56;
        for (const auto& d : e.descriptors) {
            fixed(file, p, d.role);
            put(file, p + 24, uint32_t(d.dtype));
            put(file, p + 28, uint32_t(d.e0 != 0));
            put(file, p + 32, d.b0);
            put(file, p + 40, d.b1);
            put(file, p + 48, d.e0);
            put(file, p + 56, d.e1);
            p += 64;
        }
    }

    section(4, enc_off, descriptors.size());
    vocab_off = align(file, 8);
    file.resize(vocab_off + 128);
    put(file, vocab_off, uint32_t(1));
    put(file, vocab_off + 4, uint32_t(2));
    put(file, vocab_off + 8, uint32_t(!qwen4));
    put(file, vocab_off + 12, uint32_t(qwen4 ? 3 : 1));
    for (size_t j = 0; j < 6; ++j)
        put(file, vocab_off + 56 + j * 4, int32_t(j == 0 ? 0 : (qwen4 && j == 1 ? 1 : -1)));
    put(file, vocab_off + 80, uint32_t(!qwen4));
    put(file, vocab_off + 88, strings.at("{{ messages }}"));
    token_text = align(file, 8);
    append(file, strings.at("a"));
    append(file, strings.at(qwen4 ? "b" : "é"));
    score = align(file, 8);
    append(file, -0.5f);
    append(file, 1.0f);
    type = align(file, 8);
    file.insert(file.end(), {1, 6});
    merge = 0;
    if (!qwen4) {
        merge = align(file, 8);
        append(file, uint32_t(0));
        append(file, uint32_t(1));
    }
    step = align(file, 8);
    if (qwen4) {
        for (uint32_t kind : {33u, 32u, 64u}) {
            append(file, kind);
            append(file, uint32_t(0));
            append(file, strings.at(kind == 33 ? "regex" : ""));
            append(file, uint64_t(0));
            append(file, int64_t(0));
        }
    } else {
        append(file, uint32_t(32));
        append(file, uint32_t(13));
        append(file, strings.at("regex"));
        append(file, uint64_t(0));
        append(file, int64_t(-12345));
    }
    off = vocab_off + 16;
    for (size_t array : {token_text, score, type, merge, step}) {
        put(file, off, uint64_t(array));
        off += 8;
    }
    section(5, vocab_off, file.size() - vocab_off);

    prof_off = align(file, 8);
    for (int32_t i = 0; i < 2; ++i) {
        append(file, int32_t(1));
        append(file, i + 11);
        append(file, i == 0 ? 0.25f : 0.75f);
        append(file, uint32_t(0));
    }
    section(6, prof_off, 2);

    data_off = align(file, 2097152);
    int32_t previous_layer = -2;
    size_t first = 0;
    for (size_t i = 0; i < all.size(); ++i) {
        const auto& e = all[i];
        const size_t d = dir_off + i * 136, start = align(file, e.layer == previous_layer ? 256 : 4096);
        entries.push_back(d);
        previous_layer = e.layer;
        put(file, d, strings.at(e.name));
        put(file, d + 8, strings.at("quant"));
        put(file, d + 16, strings.at("model"));
        put(file, d + 24, uint32_t((encodings[i] - enc_off) / 568));
        put(file, d + 28, uint32_t(e.shape.size()));
        for (size_t j = 0; j < e.shape.size(); ++j)
            put(file, d + 32 + j * 8, e.shape[j]);
        put(file, d + 80, e.layer);
        put(file, d + 84, e.expert);
        put(file, d + 88, e.slot);
        put(file, d + 92, uint32_t(e.payloads.size()));
        put(file, d + 96, uint64_t(first));
        put(file, d + 104, uint64_t(start));
        auto& offsets = planes.emplace_back();
        for (const auto& bytes : e.payloads) {
            const size_t p = align(file, 256);
            offsets.push_back(p);
            put(file, plane_off + first * 16, uint64_t(p));
            put(file, plane_off + first * 16 + 8, uint64_t(bytes.size()));
            file.insert(file.end(), bytes.begin(), bytes.end());
            ++first;
        }
        put(file, d + 112, uint64_t(file.size() - start));
    }
    section(7, data_off, file.size() - data_off);
    put(file, 8, uint64_t(file.size()));
}

} // namespace uka::mix::test
