#include "uka/checkpoint_disk.hpp"
#include "uka/ple_ng8.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <json-c/json.h>
#include <unistd.h>
#include <vector>

namespace {
using uka::PleNg8;
namespace fs = std::filesystem;
using Raw = std::array<uint8_t, 162>;
using Bias = std::array<uint16_t, PleNg8::width>;
using Embedding = std::array<float, PleNg8::width>;
constexpr auto stem = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
constexpr PleNg8::Context a{248300, 247000, 100000}, b{248301, 247000, 100000};
constexpr PleNg8::Rows expected_a{4182456, 36008844, 53071268, 74245787, 85019114, 108855450,
    124839739, 153247862, 178747025, 194414140, 211354736, 234455623, 256434057,
    278807237, 299686125, 304737660};

void require(bool ok, const std::string& message) {
    if (ok) return;
    std::cerr << message << '\n';
    std::exit(1);
}

struct Source {
    std::ifstream file;
    std::unique_ptr<json_object, decltype(&json_object_put)> header{nullptr, json_object_put};
    uint64_t data = 0;

    explicit Source(const fs::path& path) : file(path, std::ios::binary) {
        uint64_t bytes = 0;
        file.read(reinterpret_cast<char*>(&bytes), 8);
        require(file.good() && bytes < 100000, "Cannot open NG8 source header");
        std::string json(bytes, '\0');
        file.read(json.data(), bytes);
        header.reset(json_tokener_parse(json.c_str()));
        require(file.good() && header, "Invalid NG8 source header");
        data = 8 + bytes;
    }

    template<class T>
    void read(const std::string& key, T& dst, uint64_t skip = 0) {
        auto* tensor = json_object_object_get(header.get(), (stem + key).c_str());
        require(tensor, "Missing source tensor " + key);
        auto* offsets = json_object_object_get(tensor, "data_offsets");
        const auto off = json_object_get_uint64(json_object_array_get_idx(offsets, 0));
        file.seekg(data + off + skip);
        file.read(reinterpret_cast<char*>(&dst), sizeof(dst));
        require(file.good(), "Source tensor read failed");
    }
};

struct Slice {
    Bias bias{};
    std::array<uint64_t, 3> multipliers{23703573157769, 20109073645365, 8052911324071};
    std::array<Raw, 32> rows{};

    void write(const fs::path& path, int part) const {
        std::string header = R"({"__metadata__":{"format":"exl3_ngram_trellis","version":"1","K":"8","codebook":"mul1","row_dim":"160","rows":"32","shard_rows":"16"})";
        std::vector<char> payload;
        auto tensor = [&](const std::string& name, std::string_view dtype, std::string_view shape,
                          const void* bytes, size_t size) {
            const auto offset = payload.size();
            auto* begin = static_cast<const char*>(bytes);
            payload.insert(payload.end(), begin, begin + size);
            header += ",\"" + std::string(stem) + name + "\":{\"dtype\":\"" + std::string(dtype) +
                "\",\"shape\":" + std::string(shape) + ",\"data_offsets\":[" +
                std::to_string(offset) + "," + std::to_string(payload.size()) + "]}";
        };
        if (part == 0) {
            std::array<uint64_t, 16> sizes, offsets;
            sizes.fill(2);
            for (size_t i = 0; i < offsets.size(); ++i) offsets[i] = 2 * i;
            tensor("head_bias", "F16", "[16,160]", bias.data(), sizeof(bias));
            tensor("head_offsets", "I64", "[16]", offsets.data(), sizeof(offsets));
            tensor("head_vocab_sizes", "I64", "[16]", sizes.data(), sizeof(sizes));
            tensor("layer_multipliers", "I64", "[3]", multipliers.data(), sizeof(multipliers));
        }
        tensor("shard_" + std::to_string(part) + ".trellis", "I16", "[16,81]",
               rows.data() + part * 16, 16 * sizeof(Raw));
        header += '}';
        const uint64_t size = header.size();
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&size), 8);
        f.write(header.data(), header.size());
        f.write(payload.data(), payload.size());
        require(f.good(), "Could not write NG8 row slice");
    }

    Embedding reference(unsigned parity) const {
        auto half = [](uint16_t bits) { return double(std::bit_cast<_Float16>(bits)); };
        Embedding out;
        for (size_t h = 0; h < PleNg8::heads; ++h) {
            const auto& raw = rows[2 * h + parity];
            const double scale = half(raw[0] + 256 * raw[1]);
            for (size_t i = 0; i < PleNg8::dim; ++i) {
                uint32_t state = 0;
                for (unsigned bit = 0; bit < 16; ++bit) {
                    const auto pos = (i + PleNg8::dim - bit / 8) % PleNg8::dim;
                    state |= uint32_t((raw[2 + pos] >> (bit % 8)) & 1) << bit;
                }
                uint32_t p = state * 0x83dcd12du;
                unsigned sum = 0;
                for (int j = 0; j < 4; ++j, p >>= 8) sum += p % 256;
                const double code = _Float16(std::fma(1024 + sum, half(0x1eee), half(0xc931)));
                const size_t col = h * PleNg8::dim + i;
                out[col] = float(_Float16(code * scale + half(bias[col])));
            }
        }
        return out;
    }
};

bool equal(const float* lhs, const Embedding& rhs) {
    return std::memcmp(lhs, rhs.data(), sizeof(rhs)) == 0;
}
}

int main(int argc, char** argv) {
    using namespace uka;
    std::string error;
    Slice slice;
    std::array<Embedding, 2> full{};
    const std::array contexts{a, b};
    if (argc > 1) {
        const fs::path model(argv[1]);
        PleNg8 source;
        bool ok = source.open(model, {PleBackend::buffered_pread, 0}, error);
        require(ok, error);
        require(source.row_ids(a) == expected_a, "Real NG8 row IDs differ from reference");
        Source first(model / "ngram_embedding-00001-of-00002.safetensors");
        Source second(model / "ngram_embedding-00002-of-00002.safetensors");
        first.read("head_bias", slice.bias);
        first.read("layer_multipliers", slice.multipliers);
        for (size_t i = 0; i < contexts.size(); ++i) {
            const auto ids = source.row_ids(contexts[i]);
            for (size_t h = 0; h < ids.size(); ++h) {
                const auto shard = ids[h] / 2500012;
                (shard < 64 ? first : second).read("shard_" + std::to_string(shard) + ".trellis",
                    slice.rows[2 * h + i], (ids[h] % 2500012) * sizeof(Raw));
            }
            ok = source.lookup(std::span(&contexts[i], 1), full[i].data(), error);
            require(ok, error);
            require(equal(full[i].data(), slice.reference(i)), "Real NG8 independent decode mismatch");
        }
    } else {
        for (size_t r = 0; r < slice.rows.size(); ++r) {
            auto& packed = slice.rows[r];
            packed[1] = 0x3c; // fp16 1.0
            for (size_t i = 2; i < packed.size(); ++i) packed[i] = uint8_t(i * 97 + r * 13);
        }
        for (size_t i = 0; i < slice.bias.size(); ++i) slice.bias[i] = uint16_t(0x2800 + i % 512);
        for (size_t i = 0; i < full.size(); ++i) full[i] = slice.reference(i);
    }

    const fs::path dir = fs::path("ple-ng8_test_out") / std::to_string(getpid());
    fs::create_directories(dir);
    const auto first_path = dir / "ngram_embedding-00001-of-00002.safetensors";
    const auto second_path = dir / "ngram_embedding-00002-of-00002.safetensors";
    slice.write(first_path, 0);
    slice.write(second_path, 1);

    const std::array repeated{a, b, a, b, a};
    std::vector<float> out(repeated.size() * PleNg8::width);
    for (const auto mode : {PleBackend::resident_RAM, PleBackend::mmap,
                            PleBackend::buffered_pread, PleBackend::async_io_uring}) {
        PleNg8 table;
        bool ok = table.open(dir, {mode, 32 * PleNg8::cache_bytes_per_row}, error);
        require(ok, error);
        ok = table.lookup(repeated, out.data(), error);
        require(ok, error);
        for (size_t i = 0; i < repeated.size(); ++i)
            require(equal(out.data() + i * PleNg8::width, full[i % 2]), "Backend FP16 bit parity failed");
        require(table.stats().rows_read == 32 && table.stats().cached_rows == 32,
                "Deduplication or cache insertion failed");
        ok = table.lookup(std::span(&b, 1), out.data(), error);
        require(ok, error);
        require(table.stats().rows_read == 32 && table.stats().cache_hits == 16 &&
                equal(out.data(), full[1]), "Cache reuse failed");
        ok = table.open(dir, {mode, 16 * PleNg8::cache_bytes_per_row}, error);
        require(ok, error);
        ok = table.lookup(repeated, out.data(), error);
        require(ok, error);
        const auto stats = table.stats();
        require(stats.rows_read == 32 && stats.cached_rows == 16 && stats.evictions == 16,
                "Bounded eviction failed");
        const auto tag = ple_checkpoint_tag(&table, false);
        require(checkpoint_identity({first_path.string()}, tag) !=
                checkpoint_identity({first_path.string()}, ple_checkpoint_tag(nullptr, false)),
                "NG8 and GGUF IQ4_NL checkpoint identity collision");
        std::cout << "Backend " << table.backend_name();
        if (mode == PleBackend::async_io_uring && std::string_view(table.backend_name()) != "async_io_uring")
            std::cout << " (io_uring fallback)";
        std::cout << '\n';
        ok = table.open(dir, {mode, 0}, error);
        require(ok, error);
        ok = table.lookup(repeated, out.data(), error);
        require(ok, error);
        require(table.stats().rows_read == 32 && table.stats().cached_rows == 0, "Zero-cache dedup failed");
        for (size_t i = 0; i < repeated.size(); ++i)
            require(equal(out.data() + i * PleNg8::width, full[i % 2]), "Zero-cache parity failed");
    }

    fs::remove(second_path);
    PleNg8 incomplete;
    require(!incomplete.open(dir, {}, error), "Incomplete NG8 table accepted");
    fs::remove_all(dir);
    std::cout << (argc > 1 ? "Real sliced NG8" : "Synthetic NG8") << " parity passed\n";
}
