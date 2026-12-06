// DFly2 Teacher Export — CPU round-trip test (uka-dfly2-export-test).
//
//   1. writes a deterministic shard set (gen_v1 LCG stream) with a small config
//      exercising 64K-shard rotation boundaries
//   2. reads it back with Dfly2ShardReader and bit-compares every field
//   3. validates real-dims record geometry (~11.4 KiB fixed part)
//   4. negative checks: corrupted .bin / .idx header CRC must fail to open
//   5. emits dfly2_test_manifest.json and runs scripts/dfly2_shard_reader.py
//      --verify, which regenerates the same stream in Python (numpy path; the
//      torch tensor view is exercised when torch is installed)
//
// gen_v1 field order (shared byte-for-byte with dfly2_shard_reader.py):
//   token_id      = next() % vocab
//   position_id   = global record index
//   anchor_flag   = next() & 1
//   final_hidden  = next() & 0xFFFF          (H fp16 bit patterns)
//   kv_pairs      = next() & 0xFFFF          (P*2*n_kv*hd fp16 bit patterns)
//   sparse lists  = per paired layer: cnt = next() % 17, ids = next() % 4096
//   topk_ids      = next() % vocab           (topk)
//   topk_logits   = next() & 0xFFFF          (topk fp16 bit patterns)
//   residual_mass = float(next() % 65536) / 256.0f   (exact in fp32)

#include "uka/dfly2_export.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using uka::Dfly2ExportConfig;
using uka::Dfly2Record;
using uka::Dfly2RecordData;
using uka::Dfly2ShardReader;
using uka::Dfly2ShardWriter;

namespace {

int g_checks = 0, g_fails = 0;

void check(bool ok, const char* name) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
}

// gen_v1 deterministic stream (identical in scripts/dfly2_shard_reader.py).
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint32_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return uint32_t(s >> 33); }
};

struct ExpectedRecord {
    int32_t token_id, position_id;
    uint8_t anchor_flag;
    std::vector<uint16_t> hidden;
    std::vector<uint16_t> kv;
    std::vector<std::vector<int32_t>> sparse_lists;
    std::vector<int32_t> topk_ids;
    std::vector<uint16_t> topk_logits;
    float residual;
};

ExpectedRecord gen_record(Lcg& g, int global_i, const Dfly2ExportConfig& c) {
    ExpectedRecord r{};
    r.token_id = int32_t(g.next() % uint32_t(c.vocab_size));
    r.position_id = global_i;
    r.anchor_flag = uint8_t(g.next() & 1);
    r.hidden.resize(size_t(c.hidden_size));
    for (auto& v : r.hidden) v = uint16_t(g.next() & 0xFFFFu);
    r.kv.resize(size_t(c.kv_elems()));
    for (auto& v : r.kv) v = uint16_t(g.next() & 0xFFFFu);
    r.sparse_lists.resize(size_t(c.n_paired_layers));
    for (int i = 0; i < c.n_paired_layers; ++i) {
        const int cnt = int(g.next() % 17);
        for (int j = 0; j < cnt; ++j)
            r.sparse_lists[size_t(i)].push_back(int32_t(g.next() % 4096));
    }
    r.topk_ids.resize(size_t(c.topk));
    for (auto& v : r.topk_ids) v = int32_t(g.next() % uint32_t(c.vocab_size));
    r.topk_logits.resize(size_t(c.topk));
    for (auto& v : r.topk_logits) v = uint16_t(g.next() & 0xFFFFu);
    r.residual = float(g.next() % 65536) / 256.0f;
    return r;
}

Dfly2Record make_record(const ExpectedRecord& e, const std::vector<int32_t>& sparse_enc) {
    Dfly2Record r{};
    r.token_id = e.token_id;
    r.position_id = e.position_id;
    r.anchor_flag = e.anchor_flag;
    r.final_hidden = e.hidden.data();
    r.kv_pairs = e.kv.data();
    r.sparse_i32 = sparse_enc.data();
    r.sparse_n = int32_t(sparse_enc.size());
    r.topk_ids = e.topk_ids.data();
    r.topk_logits = e.topk_logits.data();
    r.residual_mass = e.residual;
    return r;
}

std::vector<int32_t> encode_sparse(const ExpectedRecord& e, int n_paired) {
    std::vector<int32_t> buf((size_t(n_paired) + 4096));
    std::vector<const int32_t*> lists((size_t(n_paired)));
    std::vector<int> cnts((size_t(n_paired)));
    for (int i = 0; i < n_paired; ++i) {
        lists[size_t(i)] = e.sparse_lists[size_t(i)].data();
        cnts[size_t(i)] = int(e.sparse_lists[size_t(i)].size());
    }
    const int n = uka::dfly2_encode_sparse(buf.data(), n_paired, lists.data(), cnts.data());
    buf.resize(size_t(n));
    return buf;
}

bool record_equals(const ExpectedRecord& e, const Dfly2RecordData& d, const Dfly2ExportConfig& c) {
    if (d.token_id != e.token_id || d.position_id != e.position_id ||
        d.anchor_flag != e.anchor_flag) return false;
    if (d.final_hidden != e.hidden || d.kv_pairs != e.kv) return false;
    if (d.topk_ids != e.topk_ids || d.topk_logits != e.topk_logits) return false;
    if (d.residual_mass != e.residual) return false;
    std::vector<std::vector<int32_t>> lists;
    if (!Dfly2ShardReader::decode_sparse(d, c.n_paired_layers, lists)) return false;
    return lists == e.sparse_lists;
}

bool dir_has(const std::string& dir, const char* name) {
    std::error_code ec;
    return std::filesystem::exists(std::filesystem::path(dir) / name, ec);
}

bool test_small_rotation(const std::string& dir, uint64_t seed, int n_records) {
    Dfly2ExportConfig c{};
    c.hidden_size = 64;
    c.n_paired_layers = 3;
    c.paired_layers[0] = 2; c.paired_layers[1] = 4; c.paired_layers[2] = 6;
    c.kv_heads = 2; c.head_dim = 32; c.topk = 8;
    c.vocab_size = 1024; c.tokens_per_shard = 96;

    Lcg g(seed);
    std::vector<ExpectedRecord> expected;
    expected.reserve(size_t(n_records));
    for (int i = 0; i < n_records; ++i) expected.push_back(gen_record(g, i, c));

    std::string err;
    {
        Dfly2ShardWriter w;
        if (!w.open(dir, c, err)) { std::printf("[FAIL] writer open: %s\n", err.c_str()); return false; }
        for (const auto& e : expected) {
            auto sp = encode_sparse(e, c.n_paired_layers);
            if (!w.append_record(make_record(e, sp), err)) {
                std::printf("[FAIL] append: %s\n", err.c_str());
                return false;
            }
        }
        if (!w.close(err)) { std::printf("[FAIL] close: %s\n", err.c_str()); return false; }
    }

    // Shard split: 96 + 96 + 8.
    const int shards = (n_records + 95) / 96;
    bool ok = true;
    for (int s = 0; s < shards; ++s) {
        char name[64];
        std::snprintf(name, sizeof(name), "shard_%05d.bin", s);
        const std::string path = dir + "/" + name;
        if (!dir_has(dir, name)) {
            std::printf("[FAIL] missing %s\n", name);
            ok = false;
            continue;
        }
        Dfly2ShardReader r;
        if (!r.open(path, err)) {
            std::printf("[FAIL] reader open %s: %s\n", name, err.c_str());
            ok = false;
            continue;
        }
        const auto& h = r.header();
        const uint64_t want = uint64_t(std::min(96, n_records - s * 96));
        if (h.n_records != want || h.token_base != uint64_t(s * 96) ||
            h.hidden_size != 64 || h.topk != 8 || h.n_paired != 3 ||
            h.fixed_record_bytes != c.fixed_record_bytes()) {
            std::printf("[FAIL] header mismatch in %s\n", name);
            ok = false;
            continue;
        }
        for (uint64_t i = 0; i < h.n_records; ++i) {
            Dfly2RecordData d;
            if (!r.read_record(i, d, err)) {
                std::printf("[FAIL] read %s#%llu: %s\n", name, (unsigned long long)i, err.c_str());
                ok = false;
                break;
            }
            if (!record_equals(expected[size_t(s * 96) + i], d, c)) {
                std::printf("[FAIL] record mismatch %s#%llu\n", name, (unsigned long long)i);
                ok = false;
                break;
            }
        }
    }
    return ok;
}

bool test_real_dims(const std::string& dir) {
    Dfly2ExportConfig c{};  // real target dims, single shard
    std::string err;
    Lcg g(777);
    {
        Dfly2ShardWriter w;
        if (!w.open(dir, c, err)) { std::printf("[FAIL] writer open: %s\n", err.c_str()); return false; }
        for (int i = 0; i < 8; ++i) {
            auto e = gen_record(g, i, c);
            auto sp = encode_sparse(e, c.n_paired_layers);
            if (!w.append_record(make_record(e, sp), err)) return false;
        }
        if (!w.close(err)) return false;
    }
    Dfly2ShardReader r;
    if (!r.open(dir + "/shard_00000.bin", err)) {
        std::printf("[FAIL] real-dims open: %s\n", err.c_str());
        return false;
    }
    bool ok = (r.header().n_records == 8) &&
              (r.header().fixed_record_bytes == 11672u) &&  // 12 + 5120 + 6144 + 8 + 256 + 128 + 4
              (r.header().hidden_size == 2560) && (r.header().topk == 64);
    Lcg g2(777);
    for (int i = 0; i < 8; ++i) {
        auto e = gen_record(g2, i, c);
        Dfly2RecordData d;
        if (!r.read_record(uint64_t(i), d, err) || !record_equals(e, d, c)) ok = false;
    }
    return ok;
}

bool test_corruption(const std::string& src_dir, const std::string& work_dir) {
    // Copy shard_00000.{bin,idx} into an isolated dir (a sibling shard_NNNNN
    // copy would otherwise inflate Dfly2ShardReader's directory record count),
    // corrupt header + index crc, expect open failures.
    std::error_code ec;
    const std::string good_bin = src_dir + "/shard_00000.bin";
    const std::string good_idx = src_dir + "/shard_00000.idx";
    const std::string bad_bin = work_dir + "/shard_00009.bin";
    const std::string bad_idx = work_dir + "/shard_00009.idx";
    std::filesystem::copy_file(good_bin, bad_bin, std::filesystem::copy_options::overwrite_existing, ec);
    std::filesystem::copy_file(good_idx, bad_idx, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) return false;

    std::string err;
    {   // flip one header byte -> CRC must reject
        FILE* f = std::fopen(bad_bin.c_str(), "rb+");
        if (!f) return false;
        std::fseek(f, 20, SEEK_SET);
        uint8_t b = 0;
        std::fread(&b, 1, 1, f);
        b ^= 0xFF;
        std::fseek(f, 20, SEEK_SET);
        std::fwrite(&b, 1, 1, f);
        std::fclose(f);
    }
    Dfly2ShardReader r;
    if (r.open(bad_bin, err)) { std::fputs("corrupt bin header accepted\n", stderr); return false; }

    {   // restore, then corrupt the index header instead
        std::filesystem::copy_file(good_bin, bad_bin, std::filesystem::copy_options::overwrite_existing, ec);
        FILE* f = std::fopen(bad_idx.c_str(), "rb+");
        if (!f) return false;
        std::fseek(f, 20, SEEK_SET);
        uint8_t b = 0;
        std::fread(&b, 1, 1, f);
        b ^= 0xFF;
        std::fseek(f, 20, SEEK_SET);
        std::fwrite(&b, 1, 1, f);
        std::fclose(f);
    }
    if (r.open(bad_bin, err)) { std::fputs("corrupt idx accepted\n", stderr); return false; }

    // Clean copies must still open (index fields point into shard_00009 table).
    std::filesystem::copy_file(good_bin, bad_bin, std::filesystem::copy_options::overwrite_existing, ec);
    std::filesystem::copy_file(good_idx, bad_idx, std::filesystem::copy_options::overwrite_existing, ec);
    if (!r.open(bad_bin, err)) {
        std::printf("[FAIL] clean copy rejected: %s\n", err.c_str());
        return false;
    }
    return true;
}

bool test_helpers() {
    // fp16 round-trip + known bit patterns
    bool ok = true;
    ok &= uka::dfly2_f32_to_f16(1.0f) == 0x3C00;
    ok &= uka::dfly2_f32_to_f16(0.5f) == 0x3800;
    ok &= uka::dfly2_f32_to_f16(-2.0f) == 0xC000;
    ok &= uka::dfly2_f32_to_f16(0.0f) == 0x0000;
    // Round ties to even and propagate mantissa carry into the exponent.
    ok &= uka::dfly2_f32_to_f16(1.0f + 0x1p-11f) == 0x3C00;
    ok &= uka::dfly2_f32_to_f16(1.0f + 3 * 0x1p-11f) == 0x3C02;
    ok &= uka::dfly2_f32_to_f16(1.9999f) == 0x4000;
    ok &= uka::dfly2_f32_to_f16(0x1p-25f) == 0x0000;
    ok &= uka::dfly2_f32_to_f16(3 * 0x1p-25f) == 0x0002;
    ok &= uka::dfly2_f16_to_f32(0x3C00) == 1.0f;
    ok &= uka::dfly2_f16_to_f32(0xC000) == -2.0f;
    for (float v : {0.001f, -3.14159f, 65504.0f, 1e-6f, 123.5f}) {
        const float rt = uka::dfly2_f16_to_f32(uka::dfly2_f32_to_f16(v));
        ok &= std::fabs(rt - v) <= std::fabs(v) * 0.001 + 1e-7f;
    }

    // sparse encoder: all-empty -> 0, otherwise cnt-prefixed layout
    std::vector<int32_t> buf(64);
    int32_t l0[] = {5, 9};
    int32_t l1[] = {};
    int32_t l2[] = {7};
    const int32_t* lists[3] = {l0, l1, l2};
    int cnts[3] = {2, 0, 1};
    int n = uka::dfly2_encode_sparse(buf.data(), 3, lists, cnts);
    ok &= n == 6 && buf[0] == 2 && buf[1] == 0 && buf[2] == 1 &&
          buf[3] == 5 && buf[4] == 9 && buf[5] == 7;
    int zeros[3] = {0, 0, 0};
    ok &= uka::dfly2_encode_sparse(buf.data(), 3, lists, zeros) == 0;

    // topk + residual on a small known row
    float logits[10] = {1.0f, 4.0f, -2.0f, 3.5f, 0.0f, 4.0f, 2.0f, -1.0f, 3.0f, 1.5f};
    int32_t ids[3];
    float vals[3], res = -1.0f;
    uka::dfly2_topk_residual(logits, 10, 3, ids, vals, &res);
    ok &= ids[0] == 1 && ids[1] == 5 && ids[2] == 3;   // ties -> lowest id first
    ok &= vals[0] == 4.0f && vals[1] == 4.0f && vals[2] == 3.5f;
    ok &= res > 0.0f && res < 1.0f;
    const double esum = std::exp(1.0 - 4.0) + 1.0 + std::exp(-2.0 - 4.0) + std::exp(3.5 - 4.0) +
                        std::exp(0.0 - 4.0) + 1.0 + std::exp(2.0 - 4.0) + std::exp(-1.0 - 4.0) +
                        std::exp(3.0 - 4.0) + std::exp(1.5 - 4.0);
    ok &= std::fabs(res - float(1.0 - (2.0 + std::exp(3.5 - 4.0)) / esum)) < 1e-6;
    return ok;
}

bool write_manifest(const std::string& dir, uint64_t seed, int n_records) {
    const std::string path = dir + "/dfly2_test_manifest.json";
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return false;
    std::fprintf(f, "{\"gen\": \"lcg31_v1\", \"seed\": %llu, \"n_records\": %d}\n",
                 (unsigned long long)seed, n_records);
    std::fclose(f);
    return true;
}

std::string shell_quote(const std::string& arg) {
    std::string quoted = "'";
    for (char c : arg) {
        if (c == '\'') quoted += "'\\''";
        else quoted += c;
    }
    return quoted + "'";
}

std::string find_reader_script(const char* argv0) {
    const char* env = std::getenv("UKA_DFLY2_READER");
    if (env && std::filesystem::exists(env)) return env;
    const char* cands[] = {
        "scripts/dfly2_shard_reader.py",
        "../scripts/dfly2_shard_reader.py",
        "../../scripts/dfly2_shard_reader.py",
    };
    for (const char* c : cands)
        if (std::filesystem::exists(c)) return c;
    if (argv0) {
        std::filesystem::path p = std::filesystem::path(argv0).parent_path();
        for (int up = 0; up < 4; ++up) {
            const auto cand = p / "scripts" / "dfly2_shard_reader.py";
            if (std::filesystem::exists(cand)) return cand.string();
            p = p.parent_path();
        }
    }
#ifdef UKA_DFLY2_READER_SCRIPT
    if (std::filesystem::exists(UKA_DFLY2_READER_SCRIPT)) return UKA_DFLY2_READER_SCRIPT;
#endif
    return {};
}

} // namespace

int main(int argc, char** argv) {
    const std::string root = "dfly2_export_test_out";
    const std::string dir_small = root + "/small";
    const std::string dir_real  = root + "/real";
    const std::string dir_bad   = root + "/corrupt";

    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(dir_small, ec);
    std::filesystem::create_directories(dir_real, ec);
    std::filesystem::create_directories(dir_bad, ec);

    check(test_helpers(), "helpers: fp16 round-trip, sparse codec, topk residual");

    constexpr uint64_t kSeed = 12345;
    constexpr int kNRecords = 200;   // spans 3 shards at cap 96
    check(test_small_rotation(dir_small, kSeed, kNRecords),
          "shard write+read round-trip with rotation (3 shards, 200 records)");

    check(test_real_dims(dir_real),
          "real-dims record geometry (fixed=11672B, H=2560, topk=64)");

    check(test_corruption(dir_small, dir_bad),
          "header CRC validation rejects corrupted .bin/.idx");

    // Manifest + Python reader verification
    check(write_manifest(dir_small, kSeed, kNRecords), "manifest written");
    const std::string script = find_reader_script(argc > 0 ? argv[0] : nullptr);
    if (script.empty()) {
        check(false, "python reader: scripts/dfly2_shard_reader.py not found");
    } else {
        const char* python = std::getenv("UKA_DFLY2_TEST_PYTHON");
        const std::string cmd = shell_quote(python ? python : "python3") + " " +
                                shell_quote(script) + " --verify " + shell_quote(dir_small);
        const int rc = std::system(cmd.c_str());
        check(rc == 0, "python shard reader --verify (numpy/torch)");
    }

    if (g_fails) {
        std::printf("\nFAILED: %d/%d checks\n", g_fails, g_checks);
        return 1;
    }
    std::printf("\nALL PASS (%d checks)\n", g_checks);
    return 0;
}
