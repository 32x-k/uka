// MIX1 v1 container, MAD trellis (mix.mad1 / mix.madg), and 16x128 iqr_tile
// layout specification based on MistVVK/llm-weight-tools (0BSD).

#include "uka/mix_ref_decode.hpp"
#include "uka/mix_tile_repack.hpp"
#include "uka/ple_q8_loader.hpp"
#include "uka/twx_loader.hpp"
#include "../sha256.hpp"
#include "test_fixture.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>

namespace {
using namespace uka::mix;
using namespace uka::mix::test;

template<class F>
void throws_mix(F f) {
    try {
        f();
    } catch (const MixError&) {
        return;
    }
    throw std::runtime_error("expected MixError");
}

void validate_mutations(const Fixture& f, const TempFile& temp) {
    size_t checked = 0;
    auto mutate = [&](std::string_view name, auto change, std::string_view diagnostic,
                      bool research_accepts = false, bool shallow_accepts = false) {
        auto b = f.file;
        change(b);
        temp.write(b);
        const auto strict = MixReader::open(temp.path);
        check(!strict, std::string(name) + " accepted");
        check(strict.error().contains(diagnostic), std::string(name) + ": " + strict.error());
        const auto research = MixReader::open(temp.path, {.strict_v1 = false});
        check(bool(research) == research_accepts, std::string(name) + " research boundary");
        const auto shallow = MixReader::open(temp.path, {.deep_validate = false});
        check(bool(shallow) == shallow_accepts, std::string(name) + " deep boundary");
        ++checked;
    };
    auto change = [&](std::string_view name, size_t offset, auto value, std::string_view diagnostic,
                      bool research = false, bool shallow = false) {
        mutate(name, [&](Buffer& b) { put(b, offset, value); }, diagnostic, research, shallow);
    };
    change("magic", 0, uint32_t(0), "magic");
    change("version", 4, uint32_t(2), "version");
    change("file length", 8, uint64_t(0), "file size");
    change("header reserved", 184, uint64_t(1), "reserved");
    change("string offset", 56, uint64_t(249), "noncanonical");
    change("missing strings", 64, uint64_t(0), "missing string");
    change("string leading NUL", 248, uint8_t('a'), "start and end");
    change("invalid UTF-8", 249, uint8_t(0xc0), "UTF-8");
    change("interior string reference", 16, uint64_t(2), "string start");
    change("unreferenced string", 16, uint64_t(0), "unreferenced string");
    change("duplicate string", 249, uint8_t(0), "duplicate string");
    change("metadata key order", f.meta_off + 24, f.strings.at("a.int"), "metadata key");
    change("metadata padding", f.meta_off + 12, uint32_t(1), "metadata key");
    change("metadata invalid type", f.meta_off + 8, uint32_t(99), "metadata type");
    change("metadata NaN", f.meta_off + 2 * 24 + 16, std::numeric_limits<double>::quiet_NaN(), "metadata value");
    change("section count overflow", 80, UINT64_MAX, "range outside");
    change("data missing", 176, uint64_t(0), "presence");
    change("data alignment", 168, uint64_t(f.data_off + 256), "noncanonical");
    change("data gap", f.data_off - 1, uint8_t(1), "padding");
    change("entry gap", f.planes[1][0] - 1, uint8_t(1), "padding");
    change("layer gap", f.planes[3][0] - 1, uint8_t(1), "padding");
    change("plane gap", f.planes[4][2] - 1, uint8_t(1), "padding");
    change("fixed NUL padding", f.encodings[4] + 22, uint8_t(1), "fixed string");
    change("unused descriptor slot", f.encodings[0] + 56 + 64, uint8_t(1), "unused encoding");
    change("encoding reserved", f.encodings[0] + 52, uint32_t(1), "reserved");
    change("unknown dtype", f.encodings[0] + 56 + 24, uint32_t(42), "unknown plane dtype");
    change("invalid kind", f.encodings[4] + 56 + 28, uint32_t(9), "descriptor");
    change("invalid block", f.encodings[4] + 56 + 40, int64_t(0), "descriptor");
    change("invalid extent", f.encodings[4] + 56 + 64 + 56, int64_t(3), "descriptor");
    change("first use", f.entries[0] + 24, uint32_t(1), "first-use");
    change("invalid rank", f.entries[0] + 28, uint32_t(7), "rank");
    change("invalid dimension", f.entries[0] + 32, int64_t(-1), "dimension");
    change("unused dimension", f.entries[0] + 56, int64_t(1), "unused dimension");
    mutate("shape multiplication overflow", [&](Buffer& b) {
        put(b, f.entries[0] + 32, INT64_MAX);
        put(b, f.entries[0] + 40, int64_t(3));
    }, "size product");
    change("directory order", f.entries[1], f.strings.at("a.bf16"), "directory order");
    change("invalid slot", f.entries[4] + 88, int32_t(2), "layer/expert/slot");
    change("global expert", f.entries[4] + 80, int32_t(-1), "layer/expert/slot");
    change("directory reserved", f.entries[4] + 120, uint64_t(1), "reserved");
    change("entry alignment", f.entries[4] + 104, uint64_t(f.planes[4][0] + 256), "entry offset");
    change("entry bytes", f.entries[0] + 112, uint64_t(7), "entry byte size");
    change("plane range", f.entries[4] + 96, uint64_t(0), "plane range");
    change("plane offset", f.plane_off, uint64_t(f.planes[0][0] + 1), "noncanonical");
    change("plane size", f.plane_off + 8, uint64_t(11), "plane byte size");
    change("vocab reserved", f.vocab_off + 104, uint64_t(1), "vocab header");
    change("vocab tokens missing", f.vocab_off + 16, uint64_t(0), "offsets inconsistent");
    change("vocab type", f.type, uint8_t(5), "token type");
    change("vocab score", f.score, std::numeric_limits<float>::infinity(), "vocab score");
    change("vocab merge", f.merge, uint32_t(2), "merge token");
    change("vocab step kind", f.step, uint32_t(0), "step kind");
    change("vocab padding", f.merge - 1, uint8_t(1), "padding");
    change("vocab special", f.vocab_off + 56, int32_t(2), "special token");
    change("profile reserved", f.prof_off + 12, uint32_t(1), "profile record");
    change("profile order", f.prof_off + 20, int32_t(11), "profile order");
    change("profile shares", f.prof_off + 8, 0.0f, "sum to one");
    change("MAD1 constants", f.planes[4][1], MAD_A + 4, "MAD1 constants", true);
    change("MAD1 recipe", f.encodings[4] + 56 + 64 + 40, int64_t(14), "outside strict_v1", true);
    change("MAD1 expert run", f.encodings[4] + 56 + 64 + 32, int64_t(128), "RowF32", true);
    for (size_t i : {5, 6}) {
        mutate(i == 5 ? "expert column scale" : "expert BF16 scale", [&](Buffer& b) {
            put(b, f.entries[i] + 84, int32_t(0));
            put(b, f.entries[i] + 88, int32_t(0));
        }, "RowF32", true);
    }
    mutate("MADG short closed run", [&](Buffer& b) {
        put(b, f.encodings[10] + 56 + 24, uint32_t(DType::u2));
        put(b, f.encodings[10] + 56 + 64 + 32, int64_t(16));
    }, "state width");
    change("MADG recipe", f.encodings[9] + 56 + 64 + 40, int64_t(12), "outside strict_v1", true);
    change("MAD run minimum", f.encodings[4] + 56 + 64 + 32, int64_t(8), "run_rows");
    change("MAD state minimum", f.encodings[4] + 56 + 64 + 40, int64_t(2), "state width");
    change("i8 -128", f.planes[2][0], uint8_t(128), "symmetric range", false, true);
    change("negative scale", f.planes[2][1], uint16_t(0xbf80), "negative scale", false, true);
    change("scale NaN", f.planes[4][2], std::numeric_limits<float>::quiet_NaN(), "negative scale", false, true);
    change("qmax overflow", f.planes[2][1], uint16_t(0x7f00), "qmax", false, true);
    mutate("composed scale overflow", [&](Buffer& b) {
        put(b, f.planes[5][2], 1e30f);
        put(b, f.planes[5][3], 1e30f);
    }, "qmax", false, true);
    mutate("zero codebook", [&](Buffer& b) {
        put(b, f.planes[9][1], uint32_t(0));
        put(b, f.planes[9][1] + 4, uint32_t(0x003f3f00));
    }, "all-zero MAD", false, true);
    mutate("inverse overflow", [&](Buffer& b) {
        std::fill_n(b.begin() + f.planes[3][0], 128, uint8_t(127));
        put(b, f.planes[3][1], uint16_t(0x7b80));  // 2^120
    }, "inverse fwht128", false, true);
    mutate("trailing bytes", [&](Buffer& b) {
        b.push_back(0);
        put(b, 8, uint64_t(b.size()));
    }, "trailing bytes");
    check(checked >= 18, "mutation coverage");
    std::cout << checked << " malformed fixtures rejected\n";

    auto bounded = f.file;
    std::fill_n(bounded.begin() + f.planes[3][0], 128, uint8_t(0));
    put(bounded, f.planes[3][1], uint16_t(0x7b80));
    temp.write(bounded);
    check(bool(MixReader::open(temp.path)), "inverse fallback accepts finite weights");
}

std::string hash(Bytes bytes) {
    char hex[65];
    check(uka::detail::sha256_hex(bytes.data(), bytes.size(), hex), "SHA-256");
    return hex;
}

void check_golden(Bytes data, std::string_view expected, std::string_view name) {
    const std::string got = hash(data);
    check(got == expected, std::string(name) + " SHA-256: " + got);
}

void compare_reference(const MixReader& reader) {
    Buffer decoded, tiles, manifests;
    for (size_t i = 0; i < reader.entries().size(); ++i) {
        const auto result = decode_entry(reader, i);
        if (const auto* plain = std::get_if<PlainDecode>(&result)) {
            decoded.insert(decoded.end(), plain->array.begin(), plain->array.end());
            for (float v : plain->float32)
                append(decoded, v);
            continue;
        }
        const auto& q = std::get<QuantDecode>(result);
        for (int8_t code : q.q)
            append(decoded, code);
        for (const auto* values : {&q.scale, &q.w_rot, &q.w})
            for (float v : *values)
                append(decoded, v);

        const auto& enc = reader.encoding(i);
        if (std::string_view(enc.scheme) == "i8")
            continue;
        const auto& e = reader.entries()[i];
        const size_t rows = e.rows / enc.planes[0].block[0];
        const auto bits = dtype_bits(DType(enc.planes[0].dtype));
        const auto packed = reader.plane_span(i, "codes");
        const auto tile = repack_mad1_to_iqr_tile(packed, rows, e.cols, bits, 3);
        Buffer stage(packed.size() + 8, 0x5a);
        auto dst = std::span(stage).subspan(3, packed.size());
        repack_mad1_into(packed, rows, e.cols, bits, dst, 2);
        check(std::ranges::equal(tile.bytes(), dst) && stage[2] == 0x5a && stage[3 + packed.size()] == 0x5a,
              "IQR staged range");
        throws_mix([&] { repack_mad1_into(packed, rows, e.cols, bits, dst.subspan(1)); });
        throws_mix([&] { repack_mad1_into(dst, rows, e.cols, bits, dst); });
        throws_mix([&] { repack_mad1_into(Bytes(stage).first(dst.size()), rows, e.cols, bits, dst); });
        check(reinterpret_cast<uintptr_t>(tile.bytes().data()) % 256 == 0, "tile base alignment");
        const auto serial = repack_mad1_to_iqr_tile(packed, rows, e.cols, bits);
        check(std::ranges::equal(tile.bytes(), serial.bytes()), "parallel tile bytes");
        check(std::ranges::equal(unrepack_iqr_tile_to_mad1(tile.bytes(), rows, e.cols, bits), packed),
              "tile inverse bytes");
        const auto codes = unpack_codes(packed, rows, e.cols, bits);
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < e.cols; ++c)
                check(iqr_tile_code(tile.bytes(), rows, e.cols, bits, r, c) == codes[r * e.cols + c],
                      "tile coordinate lookup");
        tiles.insert(tiles.end(), tile.bytes().begin(), tile.bytes().end());
    }

    const auto manifest = reader.compute_manifest_sha256();
    check(manifest.format == "MIX1" && manifest.version == 1 && manifest.file_bytes == reader.header().file_bytes &&
          manifest.entries.size() == reader.entries().size(), "manifest shape");
    const auto push_hash = [&](std::string_view digest) {
        manifests.insert(manifests.end(), digest.begin(), digest.end());
    };
    push_hash(manifest.file_sha256);
    for (size_t i = 0; i < manifest.entries.size(); ++i) {
        const auto& m = manifest.entries[i];
        const auto& e = reader.entries()[i];
        const auto& d = e.record;
        check(m.name == e.name && m.layer == d.layer && m.expert == d.expert && m.slot == d.slot &&
              m.offset == d.offset && m.bytes == d.bytes && m.planes.size() == d.n_planes, "manifest entry fields");
        push_hash(m.sha256);
        for (size_t j = 0; j < m.planes.size(); ++j) {
            check(m.planes[j].role == reader.encoding(i).planes[j].role &&
                  m.planes[j].bytes == reader.plane_span(i, j).size() && m.planes[j].offset % 256 == 0,
                  "manifest plane fields");
            push_hash(m.planes[j].sha256);
        }
    }

    // Reference: llm-weight-tools b445146288560a3866bd3e3346d1c6b7a41ea878.
    // Hash the complete little-endian decode arrays, forward tile bytes, and
    // ordered file/entry/plane digests from abi.py for the generated fixture.
    check_golden(decoded, "35733afc6eaa1fe3f82e1024fa19caf3a7f6cdc2fd279fa165b47e45832c8d14", "0-ULP decode");
    check_golden(tiles, "1dec651f5a294a756088701c454feb154c87f4c3d3c84060685f3ba7e2af762c", "Wave32 tile layout");
    check_golden(manifests, "f383856ed186a38bb8a3de4a1128b2b9908fccd6e540e58635ec006dcaac9d41", "manifest");
}

void test_parallel_padding() {
    // Every short BF16 payload except the last leaves a gap before the
    // next tensor. Cross the parallel threshold with unaligned group tails.
    std::vector<std::string> names(522);
    std::vector<Tensor> tensors;
    for (size_t i = 0; i < names.size(); ++i) {
        names[i] = "x." + std::to_string(1000 + i);
        Tensor t{names[i], "plain", "", {1}, -1, -1, -1, {}, {}};
        t.plane({"codes", DType::bf16, 1, 1}, Buffer{0x80, 0x3f});
        tensors.push_back(std::move(t));
    }
    Fixture fixture(tensors);
    const TempFile temp;
    temp.write(fixture.file);
    check(bool(MixReader::open(temp.path)), "valid multi-entry padding");
    for (size_t index : {521, 255, 1}) {
        // Keep later corruptions in place. Diagnostics must be independent
        // of the order in which the workers encounter them.
        fixture.file.at(fixture.planes.at(index).at(0) - 1) = 1;
        temp.write(fixture.file);
        const auto r = MixReader::open(temp.path, {.deep_validate = false, .strict_v1 = false});
        check(!r && r.error().starts_with(std::string(temp.path) + ": " + names[index] + ": non-zero padding"),
              "first malformed padding in directory order");
    }
}

void fast() {
    test_parallel_padding();
    Buffer mad(1u << MAX_STATE_BITS);
    for (uint32_t st = 0; st < mad.size(); ++st)
        mad[st] = uint8_t(mad_value(st));
    check_golden(mad, "027e64a4ac1ff84898b2b958d312dcbe833d4337d56bb960645f6fc9adc001b7", "MAD16");

    std::array<float, BLOCK_K> values;
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = float(int(i) - 64) / 8;
    auto twice = values;
    unrotate_weight(twice);
    unrotate_weight(twice);
    for (size_t i = 0; i < values.size(); ++i)
        check(twice[i] == BLOCK_K * values[i], "FWHT squared is 128 I");

    for (unsigned bits = 2; bits <= 7; ++bits) {
        std::vector<bool> seen(64 * bits);
        for (size_t lane = 0; lane < 32; ++lane) {
            for (size_t dw = 0; dw < 2 * bits; ++dw) {
                const auto off = unit_dword_index(bits, lane, dw);
                check(off < seen.size() && !seen[off], "tile dword permutation");
                seen[off] = true;
            }
        }
    }
    check(unpack_codes(Buffer{0x95, 0x01}, 1, 3, 3) == Buffer{5, 2, 6}, "LSB codes across byte boundary");
    {
        // A 6-bit stream may start unaligned and end at the last 48-byte
        // half block. Exercise uneven worker ranges and all three planes.
        constexpr size_t rows = 80, cols = 384;
        Buffer input(1 + tile_bytes(rows, cols, 6));
        uint32_t v = 127;
        for (auto& b : input) {
            v = v * 1664525u + 1013904223u;
            b = uint8_t(v >> 24);
        }
        const auto codes = Bytes(input).subspan(1);
        const auto packed = repack_mad1_to_iqr_tile(codes, rows, cols, 6, 3);
        check(std::ranges::equal(unrepack_iqr_tile_to_mad1(packed.bytes(), rows, cols, 6), codes),
              "unaligned six-bit tile inverse");
    }
    throws_mix([] { unpack_codes(Buffer{0x95, 0x03}, 1, 3, 3); });
    throws_mix([] { unpack_codes({}, 1, 3, 3); });
    throws_mix([] { tile_bytes(15, 128, 4); });
    throws_mix([] { tile_bytes(16, 127, 4); });
    throws_mix([] { tile_bytes(16, 128, 8); });
    throws_mix([] { tile_bytes(SIZE_MAX / 16 * 16, 256, 7); });
    throws_mix([] { repack_mad1_to_iqr_tile({}, 16, 128, 4); });
    throws_mix([] { repack_mad1_to_iqr_tile(Buffer(1024), 16, 128, 4, 0); });
    throws_mix([] { unrepack_iqr_tile_to_mad1({}, 16, 128, 4); });
    throws_mix([] { iqr_tile_code(Buffer(1024), 16, 128, 4, 16, 0); });
}

void integration() {
    const Fixture fixture;
    const TempFile temp;
    temp.write(fixture.file);
    {
        auto reader = MixReader::open(temp.path, {.deep_validate = true, .strict_v1 = true});
        check(bool(reader), reader ? "" : reader.error());
        check(reader->entries().size() == 11, "entry count");
        check(reader->string_at(reader->header().arch_id) == "arch", "header strings");
        const auto* named = reader->find_entry("u3");
        check(named == &reader->entries()[5] && named->index == 5 && !reader->find_entry("absent"), "name index");
        check(reader->find_expert(1, 11, 0) == &reader->entries()[4] &&
              reader->find_expert(7, 17, 0) == &reader->entries()[10] &&
              !reader->find_expert(1, 11, 1) && !reader->find_expert(7, 17, 2), "expert index");
        check(std::get<int64_t>(reader->meta().at("a.int")) == -123 &&
              std::get<std::string_view>(reader->meta().at("b.str")) == "value" &&
              std::get<double>(reader->meta().at("c.f64")) == 0.25, "metadata access");
        const auto* v = reader->vocab();
        check(v && v->tokens == std::vector<std::string_view>{"a", "é"} &&
              v->scores == std::vector<float>{-0.5f, 1.0f} && v->types == Buffer{1, 6} &&
              v->merges[0] == std::array<uint32_t, 2>{0, 1} && v->steps[0].arg0 == "regex" &&
              v->steps[0].iarg == -12345 && v->chat_template == "{{ messages }}" &&
              v->header.bos == 0 && v->header.add_bos == 1, "vocab access");
        check(reader->profile().size() == 2 && reader->profile()[1].share == 0.75f, "profile access");
        compare_reference(*reader);
    }
    validate_mutations(fixture, temp);
    Buffer empty(249);
    put(empty, 0, MIX_MAGIC);
    put(empty, 4, MIX_VERSION);
    put(empty, 8, uint64_t(empty.size()));
    put(empty, 56, uint64_t(248));
    put(empty, 64, uint64_t(1));
    temp.write(empty);
    {
        const auto r = MixReader::open(temp.path);
        check(bool(r) && r->entries().empty() && r->meta().empty() && !r->vocab() && r->profile().empty(),
              "metadata-only empty container");
    }
    put(empty, 168, uint64_t(256));
    temp.write(empty);
    check(!MixReader::open(temp.path), "nonzero empty section offset");
    temp.write(Bytes(empty).first(247));
    check(!MixReader::open(temp.path), "truncated header");
}

void smoke_or_bench() {
    if (const auto* path = std::getenv("UKA_TEST_MIX"); path && *path) {
        const auto reader = MixReader::open(path);
        check(bool(reader), reader ? "" : reader.error());
        check(!reader->entries().empty(), "model file has no tensors");
        for (size_t i = 0; i < reader->entries().size(); ++i) {
            const auto& enc = reader->encoding(i);
            if (std::string_view(enc.scheme) != "mix.mad1")
                continue;
            const auto& e = reader->entries()[i];
            const auto bits = dtype_bits(DType(enc.planes[0].dtype));
            const Bytes codes = reader->plane_span(i, 0).first(tile_bytes(16, e.cols, bits));
            auto tile = repack_mad1_to_iqr_tile(codes, 16, e.cols, bits);
            check(std::ranges::equal(unrepack_iqr_tile_to_mad1(tile.bytes(), 16, e.cols, bits), codes),
                  "model tile round-trip");
            break;
        }
        std::cout << "Loaded " << reader->entries().size() << " entries from " << path << '\n';
        return;
    }

    std::cout << "SKIP real-model smoke (UKA_TEST_MIX is unset)\n";
    constexpr size_t rows = 4096, cols = 4096;
    constexpr unsigned bits = 4;
    const auto input = make_codes(rows, cols, bits);
    const auto warmup = repack_mad1_to_iqr_tile(input, rows, cols, bits);
    check(reinterpret_cast<uintptr_t>(warmup.bytes().data()) % 256 == 0 &&
          unrepack_iqr_tile_to_mad1(warmup.bytes(), rows, cols, bits) == input, "benchmark warmup parity");
    std::array<std::array<double, 5>, 2> samples{};
    for (size_t i = 0; i < samples[0].size(); ++i) {
        for (size_t j = 0; j < samples.size(); ++j) {
            const auto bucket = (i + j) % 2;
            const auto start = std::chrono::steady_clock::now();
            const auto out = repack_mad1_to_iqr_tile(input, rows, cols, bits, bucket == 0 ? 1 : 4);
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
            check(std::ranges::equal(out.bytes(), warmup.bytes()), "benchmark worker parity");
            samples[bucket][i] = (double(input.size()) / 1048576) / elapsed.count();
        }
    }
    for (size_t i = 0; i < samples.size(); ++i) {
        auto& s = samples[i];
        std::ranges::sort(s);
        std::cout << "4096x4096 u4, " << (i == 0 ? 1 : 4) << " worker(s), "
                  << s[2] << " MiB/s median (" << s.front() << '-' << s.back() << ", 5 runs)\n";
    }
}

int64_t rss_kib() {
    std::ifstream smaps("/proc/self/smaps_rollup");
    for (std::string field; smaps >> field; smaps.ignore(std::numeric_limits<std::streamsize>::max(), '\n')) {
        if (field == "Rss:") {
            int64_t rss;
            check(bool(smaps >> rss), "parse process RSS");
            return rss;
        }
    }
    throw std::runtime_error("read process RSS from smaps_rollup");
}

template<class F>
auto measure_load(std::string_view label, F&& load) {
    const auto rss_before = rss_kib();
    const auto start = std::chrono::steady_clock::now();
    auto result = load();
    const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
    const auto rss_after = rss_kib();
    check(bool(result), result ? "" : result.error());
    std::cout << label << ": " << elapsed.count() << " ms, RSS delta " << rss_after - rss_before << " KiB\n";
    return std::move(*result);
}

void test_twx() {
    const std::array<int32_t, 2> layers{3, 7};
    std::vector<Tensor> indexers;
    const std::array<std::string, 2> prefixes{
        "model.language_model.layers.3.self_attn.indexer.",
        "model.language_model.layers.7.self_attn.indexer."};
    const std::array<std::string_view, 3> suffixes{
        "index_qk_proj.weight", "k_layernorm.weight", "q_layernorm.weight"};
    const std::array<std::array<uint16_t, 2>, 2> norms{{{0xbf00, 0x3f80}, {0x3e80, 0xc000}}};
    std::array<std::array<std::string, 3>, 2> names;
    for (size_t i = 0; i < layers.size(); ++i) {
        for (size_t t = 0; t < suffixes.size(); ++t) {
            names[i][t] = prefixes[i] + std::string(suffixes[t]);
            Tensor entry{names[i][t], "plain", "", t == 0 ? std::vector<int64_t>{4, 3}
                                                          : std::vector<int64_t>{2},
                         layers[i], -1, -1, {}, {}};
            Buffer data;
            if (t == 0) {
                for (uint16_t j = 0; j < 12; ++j)
                    append(data, uint16_t(0x3f00 + layers[i] + j));
            } else {
                for (uint16_t bits : norms[t - 1])
                    append(data, bits);
            }
            entry.plane({"codes", DType::bf16, 1, 1}, std::move(data));
            indexers.push_back(std::move(entry));
        }
    }
    // Independent Python struct.pack/hashlib oracle for the upstream byte layout.
    constexpr std::array<uint8_t, 32> expected{
        0x78, 0xa3, 0x72, 0x1c, 0xab, 0xab, 0x87, 0x09, 0x93, 0xb2, 0x48, 0xff, 0x9e, 0xaf, 0x1c, 0x89,
        0x15, 0x25, 0x02, 0x0f, 0xdc, 0x43, 0x74, 0xa1, 0x97, 0x3a, 0x31, 0x9e, 0x89, 0x31, 0x18, 0xb1};
    Fixture fixture(indexers);
    const TempFile mix_file;
    mix_file.write(fixture.file);
    const auto digest = [&] {
        const auto mix = measure_load("Synthetic MIX open", [&] { return MixReader::open(mix_file.path); });
        return measure_load("Synthetic MIX indexer SHA-256", [&] {
            return compute_indexer_sha256_xestrata_gguf(mix, layers, 2, 1, 3);
        });
    }();
    check(digest == expected, "XESTRATA_GGUF digest differs from the oracle");

    Buffer twx(64);
    fixed(twx, 0, "TWX1");
    put(twx, 4, uint32_t(1));
    std::ranges::copy(expected, twx.begin() + 8);
    for (size_t offset = 40; offset < 60; offset += 4)
        put(twx, offset, uint32_t(2));
    std::array<float, 20> values;
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = (float(i) - 8.0f) * 0.25f;
        append(twx, values[i]);
    }
    const uka::TwxVerifyOptions options{.expected_layers = 2, .expected_dim = 2, .expected_rot = 2,
                                        .expected_proj = 2, .expected_flags = 2,
                                        .expected_indexer_sha256 = digest};
    const TempFile twx_file;
    twx_file.write(twx);
    const auto model = measure_load("Synthetic TWX1 load", [&] { return uka::TwxModel::load(twx_file.path, options); });
    check(std::ranges::equal(model.body(), values) && model.indexer_sha256() == expected &&
          model.layers() == 2 && model.dim() == 2 && model.rot() == 2 &&
          model.proj() == 2 && model.flags() == 2 && !model.layer(2), "TWX1 geometry and float body");
    const auto layer = model.layer(1);
    check(layer && std::ranges::equal(layer->mean, std::span(values).subspan(10, 2)) &&
          std::ranges::equal(layer->projection, std::span(values).subspan(12, 4)) &&
          std::ranges::equal(layer->synthesis, std::span(values).subspan(16, 4)), "TWX1 layer layout");

    const auto reject = [&](std::string_view reason, auto mutate) {
        auto bad = twx;
        mutate(bad);
        twx_file.write(bad);
        const auto result = uka::TwxModel::load(twx_file.path, options);
        check(!result && result.error().find(reason) != std::string::npos, reason);
        std::cout << "TWX1 rejected: " << reason << '\n';
    };
    reject("magic", [](Buffer& b) { b[0] = 'X'; });
    reject("version", [](Buffer& b) { b[4] = 2; });
    reject("padding", [](Buffer& b) { b[63] = 1; });
    reject("length", [](Buffer& b) { b.pop_back(); });
    reject("length", [](Buffer& b) { append(b, 0.0f); });
    reject("nonfinite", [](Buffer& b) { put(b, 64, 0x7fc00000u); });
    reject("nonfinite", [](Buffer& b) { put(b, b.size() - 4, 0x7f800000u); });
    reject("SHA-256", [](Buffer& b) { b[8] ^= 1; });
    reject("geometry or flags mismatch", [](Buffer& b) { b[56] = 1; });
    reject("invalid TWX1 geometry", [](Buffer& b) { put(b, 48, UINT32_MAX); });
    auto oversized = twx;
    put(oversized, 40, UINT32_MAX);
    put(oversized, 44, UINT32_MAX);
    put(oversized, 48, UINT32_MAX);
    put(oversized, 56, uint32_t(0));
    twx_file.write(oversized);
    const auto large = uka::TwxModel::load(twx_file.path, {});
    check(!large && large.error().find("length") != std::string::npos, "overflow-sized TWX1 geometry");

    put(fixture.file, fixture.planes[0][0], uint16_t(0x7f80));
    mix_file.write(fixture.file);
    const auto bad_mix = MixReader::open(mix_file.path);
    check(bool(bad_mix), "structurally valid MIX with nonfinite indexer projection");
    check(!compute_indexer_sha256_xestrata_gguf(*bad_mix, layers, 2, 1, 3), "nonfinite indexer");
    check(!compute_indexer_sha256_xestrata_gguf(*bad_mix, layers, 2, 1, 4), "incorrect projection shape");
    check(!compute_indexer_sha256_xestrata_gguf(*bad_mix, std::array<int32_t, 1>{15}, 2, 1, 3),
          "missing indexer layer");
}

constexpr std::string_view ple_tensor = "per_layer_token_embd.weight";

void test_ple_q8() {
    Buffer gguf{'G', 'G', 'U', 'F'};
    append(gguf, uint32_t(3));
    append(gguf, uint64_t(2)); // tensors
    append(gguf, uint64_t(1)); // metadata
    const auto str = [&](std::string_view text) {
        append(gguf, uint64_t(text.size()));
        gguf.insert(gguf.end(), text.begin(), text.end());
    };
    str("strata.ple.format");
    append(gguf, uint32_t(8));
    str("Q8_0");
    const auto tensor = [&](std::string_view name, uint64_t columns, uint64_t rows, uint64_t offset) {
        str(name);
        append(gguf, uint32_t(2));
        append(gguf, columns);
        append(gguf, rows);
        append(gguf, uint32_t(8));
        append(gguf, offset);
    };
    constexpr size_t cols = 35, row_bytes = 68;
    tensor("other.weight", 32, 1, 224); // Descriptors need not be in storage order.
    tensor(ple_tensor, cols, 3, 0);
    const size_t header_end = gguf.size();
    const size_t data = align(gguf, 32);
    const std::array<uint16_t, 6> scales{0x3c00, 0x3800, 0x0001, 0x3c01, 0xbc00, 0x4000};
    const std::array<float, 6> oracle_scales{1.0f, 0.5f, 0x1p-24f, 1.0f + 0x1p-10f, -1.0f, 2.0f};
    const auto quant = [](size_t row, size_t col) { return int((83 * row + 13 * col) % 256) - 128; };
    for (size_t row = 0; row < 3; ++row) {
        for (size_t block = 0; block < 2; ++block) {
            append(gguf, scales[2 * row + block]);
            for (size_t i = 0; i < 32; ++i)
                append(gguf, int8_t(quant(row, 32 * block + i)));
        }
    }
    align(gguf, 32);
    append(gguf, uint16_t(0x3c00));
    gguf.resize(gguf.size() + 32, 42);

    const TempFile file;
    file.write(gguf);
    {
        const auto model = measure_load("Synthetic PLE Q8_0 mmap", [&] { return uka::PleQ8Model::load(file.path); });
        const auto shape = model.shape(ple_tensor);
        check(shape && shape->columns == cols && shape->rows == 3, "Q8_0 tensor shape");
        const std::array<uint64_t, 4> rows{2, 0, 2, 1};
        std::array<float, rows.size() * cols> decoded;
        std::array<uint16_t, rows.size() * cols> bf16;
        check(bool(model.lookup(ple_tensor, rows, decoded)), "FP32 row lookup");
        check(bool(model.lookup_bf16(ple_tensor, rows, bf16)), "BF16 row lookup");
        for (size_t i = 0; i < rows.size(); ++i) {
            for (size_t col = 0; col < cols; ++col) {
                const float want = oracle_scales[2 * rows[i] + col / 32] * quant(rows[i], col);
                const uint32_t bits = std::bit_cast<uint32_t>(want);
                uint32_t rounded = bits >> 16;
                const uint32_t tail = bits & 0xffff;
                if (tail > 0x8000 || (tail == 0x8000 && (rounded % 2)))
                    ++rounded;
                check(std::bit_cast<uint32_t>(decoded[i * cols + col]) == bits, "Q8_0 FP32 bit parity");
                check(bf16[i * cols + col] == rounded, "Q8_0 BF16 round-to-nearest-even");
            }
        }
        check(bool(model.lookup(ple_tensor, {}, {})), "empty lookup");
        check(!model.lookup("unknown.weight", rows, decoded), "unknown tensor");
        check(!model.lookup(ple_tensor, rows, std::span(decoded).first(cols)), "short output span");
        check(!model.lookup(ple_tensor, std::array<uint64_t, 1>{3}, std::span(decoded).first(cols)), "invalid row");
        // A later invalid index must not be used for a page hint or allow
        // partial results from the rows preceding it.
        decoded.fill(123.0f);
        const std::array<uint64_t, 4> invalid_ids{2, 0, UINT64_MAX, 1};
        const auto invalid = model.lookup(ple_tensor, invalid_ids, decoded);
        check(!invalid && invalid.error().find("out of range") != std::string::npos &&
              std::ranges::all_of(decoded, [](float x) { return x == 123.0f; }),
              "invalid row in a batch leaves output untouched");
        std::array<float, 32> other;
        check(bool(model.lookup("other.weight", std::array<uint64_t, 1>{0}, other)) &&
              std::ranges::all_of(other, [](float x) { return x == 42.0f; }), "lookup second tensor");
    }
    const auto reject = [&](std::string_view reason, auto mutate) {
        auto bad = gguf;
        mutate(bad);
        file.write(bad);
        const auto result = uka::PleQ8Model::load(file.path);
        check(!result && result.error().find(reason) != std::string::npos, reason);
        std::cout << "PLE rejected: " << reason << '\n';
    };
    reject("magic", [](Buffer& b) { b[0] = 'X'; });
    reject("version", [](Buffer& b) { b[4] = 4; });
    reject("padding", [&](Buffer& b) { b.at(header_end) = 1; });
    reject("padding", [&](Buffer& b) { b.at(data + 3 * row_bytes) = 1; });
    reject("out of bounds", [](Buffer& b) { b.pop_back(); });
    reject("payload length", [](Buffer& b) { b.push_back(0); });
    reject("tensor offset", [&](Buffer& b) { put(b, header_end - 8, uint64_t(32)); });
    reject("tensor size", [&](Buffer& b) { put(b, header_end - 28, UINT64_MAX); });
    reject("2D Q8_0 tensor", [&](Buffer& b) { put(b, header_end - 12, uint32_t(2)); });

    put(gguf, data + row_bytes, uint16_t(0x7c00));
    file.write(gguf);
    const auto model = uka::PleQ8Model::load(file.path);
    check(bool(model), "unrequested rows remain lazy");
    std::array<float, 2 * cols> decoded;
    decoded.fill(123.0f);
    check(bool(model->lookup(ple_tensor, std::array<uint64_t, 1>{0}, std::span(decoded).first(cols))),
          "finite row still decodes when another row has an invalid scale");
    decoded.fill(123.0f);
    const auto invalid = model->lookup(ple_tensor, std::array<uint64_t, 2>{0, 1}, decoded);
    check(!invalid && invalid.error().find("nonfinite") != std::string::npos &&
          std::ranges::all_of(decoded, [](float x) { return x == 123.0f; }), "invalid scale leaves output untouched");
}

int cpu_loader_smoke() {
    namespace fs = std::filesystem;
    const char* dir = std::getenv("UKA_TEST_CPU_LOADER_MODEL_DIR");
    if (!dir || !*dir || !fs::is_directory(dir)) {
        std::cout << "SKIP real loader smoke: set UKA_TEST_CPU_LOADER_MODEL_DIR to the model directory\n";
        return 77;
    }
    const auto mix_path = fs::path(dir) / "Qwen4-35B-A3B-mix-xl.mix";
    const auto ple_path = fs::path(dir) / "Qwen4-35B-A3B-PLE-Q8_0.gguf";
    std::vector<fs::path> twx_paths;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".twx" &&
            !fs::exists(entry.path().string() + ".aria2"))
            twx_paths.push_back(entry.path());
    }
    for (const auto& path : {mix_path, ple_path}) {
        if (!fs::is_regular_file(path) || fs::exists(path.string() + ".aria2")) {
            std::cout << "SKIP real loader smoke: missing or incomplete " << path.filename() << '\n';
            return 77;
        }
    }
    if (twx_paths.empty()) {
        std::cout << "SKIP real loader smoke: no completed .twx file\n";
        return 77;
    }

    const std::array<int32_t, 10> layers{3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
    const auto mix = measure_load("Real MIX structural open", [&] {
        return MixReader::open(mix_path, {.deep_validate = false, .strict_v1 = false});
    });
    const auto digest = measure_load("Real MIX indexer SHA-256", [&] {
        return compute_indexer_sha256_xestrata_gguf(mix, layers, 128, 4, 2048);
    });
    const uka::TwxVerifyOptions options{.expected_layers = 10, .expected_dim = 128, .expected_rot = 64,
                                        .expected_proj = 64, .expected_flags = 2,
                                        .expected_indexer_sha256 = digest};
    std::ranges::sort(twx_paths);
    measure_load("Real TWX1 load and MIX digest match", [&]() -> std::expected<uka::TwxModel, std::string> {
        for (const auto& path : twx_paths) {
            auto candidate = uka::TwxModel::load(path, options);
            if (candidate)
                return candidate;
            std::cout << candidate.error() << '\n';
        }
        return std::unexpected("no TWX1 fit matches real MIX indexers and geometry");
    });
    const auto ple = measure_load("Real PLE Q8_0 mmap", [&] { return uka::PleQ8Model::load(ple_path); });
    const auto shape = ple.shape(ple_tensor);
    check(shape && shape->columns == 128 && shape->rows >= 3, "real PLE shape");
    const std::array<uint64_t, 3> rows{0, shape->rows / 2, shape->rows - 1};
    std::vector<float> decoded(rows.size() * shape->columns);
    const auto result = ple.lookup(ple_tensor, rows, decoded);
    check(bool(result), result ? "" : result.error());
    check(std::ranges::all_of(decoded, [](float value) { return std::isfinite(value); }), "real PLE rows finite");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc == 2 ? argv[1] : "";
        if (mode == "--fast")
            fast();
        else if (mode == "--integration")
            integration();
        else if (mode == "--smoke-or-bench")
            smoke_or_bench();
        else if (mode == "--cpu-loaders") {
            test_twx();
            test_ple_q8();
        } else if (mode == "--cpu-loaders-real") {
            return cpu_loader_smoke();
        } else {
            throw std::runtime_error("unknown MIX test mode");
        }
        return 0;
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
}
