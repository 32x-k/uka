#include "uka/gguf.hpp"
#include "uka/direct_reader.hpp"
#include "uka/qwen4exp_support.hpp"
#include "uka/native_mtp.hpp"
#include "uka/tree_indexer_layout.hpp"

#include <openssl/evp.h>

#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr uint32_t GGUF_UINT32 = 4;
constexpr uint32_t GGUF_STRING = 8;
constexpr uint32_t GGUF_ARRAY = 9;
constexpr uint32_t GGUF_UINT64 = 10;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "CHECK failed at line " << __LINE__ << ": " #cond "\n"; \
        return 1; \
    } \
} while (0)

void put32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(uint8_t(v >> (8 * i)));
}
void put64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(uint8_t(v >> (8 * i)));
}
void putstr(std::vector<uint8_t>& b, const std::string& s) {
    put64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
void pad32(std::vector<uint8_t>& b) {
    while (b.size() & 31) b.push_back(0);
}

struct TestTensor {
    std::string name;
    uka::TensorType type;
    std::vector<uint64_t> dims;
};

void write_u32_kv(std::vector<uint8_t>& b, const char* key, uint32_t v) {
    putstr(b, key);
    put32(b, GGUF_UINT32);
    put32(b, v);
}
void write_u64_array_kv(std::vector<uint8_t>& b, const char* key, const std::vector<uint64_t>& vals) {
    putstr(b, key);
    put32(b, GGUF_ARRAY);
    put32(b, GGUF_UINT64);
    put64(b, vals.size());
    for (uint64_t v : vals) put64(b, v);
}
void write_string_kv(std::vector<uint8_t>& b, const char* key, const std::string& v) {
    putstr(b, key);
    put32(b, GGUF_STRING);
    putstr(b, v);
}

std::vector<uint8_t> qwen4_metadata() {
    std::vector<uint8_t> meta;
    write_string_kv(meta, "general.architecture", "qwen4exp");
    write_u32_kv(meta, "qwen4exp.block_count", 41);
    write_u32_kv(meta, "qwen4exp.nextn_predict_layers", 1);
    write_u32_kv(meta, "qwen4exp.context_length", 1048576);
    write_u32_kv(meta, "qwen4exp.embedding_length", 2048);
    write_u32_kv(meta, "qwen4exp.attention.head_count", 16);
    write_u32_kv(meta, "qwen4exp.attention.head_count_kv", 2);
    write_u32_kv(meta, "qwen4exp.attention.key_length", 256);
    write_u32_kv(meta, "qwen4exp.attention.value_length", 256);
    write_u32_kv(meta, "qwen4exp.rope.dimension_count", 64);
    write_u32_kv(meta, "qwen4exp.full_attention_interval", 4);
    write_u32_kv(meta, "qwen4exp.expert_count", 256);
    write_u32_kv(meta, "qwen4exp.expert_used_count", 8);
    write_u32_kv(meta, "qwen4exp.expert_feed_forward_length", 512);
    write_u32_kv(meta, "qwen4exp.expert_shared_feed_forward_length", 512);
    write_u32_kv(meta, "qwen4exp.ssm.conv_kernel", 4);
    write_u32_kv(meta, "qwen4exp.ssm.state_size", 128);
    write_u32_kv(meta, "qwen4exp.ssm.group_count", 16);
    write_u32_kv(meta, "qwen4exp.ssm.time_step_rank", 32);
    write_u32_kv(meta, "qwen4exp.ssm.inner_size", 4096);
    write_u32_kv(meta, "qwen4exp.hyper_connection.count", 4);
    write_u32_kv(meta, "qwen4exp.hyper_connection.low_rank", 256);
    write_u32_kv(meta, "qwen4exp.attention.indexer.head_count", 4);
    write_u32_kv(meta, "qwen4exp.attention.indexer.key_length", 128);
    write_u32_kv(meta, "qwen4exp.attention.indexer.top_k", 2048);
    write_u32_kv(meta, "qwen4exp.embedding_length_per_layer_input", 128);
    write_u32_kv(meta, "qwen4exp.ple.ngram_size", 3);
    write_u32_kv(meta, "qwen4exp.ple.heads_per_ngram", 8);
    write_u64_array_kv(meta, "qwen4exp.ple.layers", {1});
    write_u64_array_kv(meta, "qwen4exp.ple.layer_multipliers", {23703573157769ULL, 20109073645365ULL, 8052911324071ULL});
    std::vector<uint64_t> offs(16), sizes(16), ratios(41, 0);
    for (size_t i = 0; i < 16; ++i) {
        offs[i] = i * 10000000ULL;
        sizes[i] = 10000000ULL + i;
    }
    for (size_t i = 3; i < ratios.size(); i += 4) ratios[i] = 4;
    write_u64_array_kv(meta, "qwen4exp.ple.head_offsets", offs);
    write_u64_array_kv(meta, "qwen4exp.ple.head_vocab_sizes", sizes);
    write_u64_array_kv(meta, "qwen4exp.attention.compress_ratios", ratios);
    return meta;
}

void write_shard(const fs::path& path, const std::vector<TestTensor>& tensors,
                 const std::vector<uint8_t>& meta = qwen4_metadata(), uint64_t kv_count = 33) {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    put32(out, 3);
    put64(out, tensors.size());
    put64(out, kv_count);
    out.insert(out.end(), meta.begin(), meta.end());

    struct Pending { uint64_t rel; uint64_t bytes; };
    std::vector<Pending> pend;
    uint64_t rel = 0;
    for (const auto& t : tensors) {
        putstr(out, t.name);
        put32(out, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) put64(out, d);
        put32(out, static_cast<uint32_t>(t.type));
        uint64_t rows = 1;
        for (size_t i = 1; i < t.dims.size(); ++i) rows *= t.dims[i];
        const uint64_t bytes = uka::tensor_nbytes(t.type, t.dims[0], rows);
        pend.push_back({rel, bytes});
        put64(out, rel);
        rel = (rel + bytes + 31) & ~uint64_t(31);
    }
    pad32(out);
    const uint64_t data_base = out.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    // Tensor payload bytes are irrelevant to these metadata tests.  Writing only
    // the final byte of each payload keeps large blk.40 expert fixtures sparse.
    for (const auto& p : pend) {
        f.seekp(static_cast<std::streamoff>(data_base + p.rel + p.bytes - 1));
        f.put('\0');
    }
}

bool sha256_hex(const fs::path& path, std::string& hex) {
    std::ifstream in(path, std::ios::binary);
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!in || !ctx) return false;
    EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);
    char buf[4096];
    while (in) {
        in.read(buf, sizeof(buf));
        if (in.gcount() > 0) EVP_DigestUpdate(ctx, buf, static_cast<size_t>(in.gcount()));
    }
    unsigned char digest[32];
    unsigned int len = 0;
    EVP_DigestFinal_ex(ctx, digest, &len);
    EVP_MD_CTX_free(ctx);
    static constexpr char h[] = "0123456789abcdef";
    hex.clear();
    for (unsigned i = 0; i < len; ++i) {
        hex.push_back(h[digest[i] >> 4]);
        hex.push_back(h[digest[i] & 15]);
    }
    return len == 32;
}

int test_rope_sources() {
    const auto dir = fs::current_path() / "rope-shards";
    fs::create_directories(dir);
    const auto file = dir / "flash.gguf";
    std::vector<uint8_t> meta;
    write_string_kv(meta, "general.architecture", "qwen4exp");
    write_u32_kv(meta, "qwen4exp.block_count", 48);
    write_u32_kv(meta, "qwen4exp.embedding_length", 2560);
    write_u32_kv(meta, "qwen4exp.expert_count", 512);
    write_string_kv(meta, "qwen4exp.rope.scaling.type", "yarn");
    write_u32_kv(meta, "qwen4exp.rope.scaling.factor", 4);
    write_u32_kv(meta, "qwen4exp.rope.scaling.original_context_length", 262144);
    write_u32_kv(meta, "qwen4exp.rope.scaling.yarn_beta_fast", 16);
    write_shard(file, {{"probe", uka::TensorType::F32, {32, 1}}}, meta, 8);
    uka::GgufModel model;
    std::string err;
    CHECK(model.open(file.string(), err));
    CHECK(model.config().yarn && model.config().factor == 4 && model.config().beta_fast == 16);
    std::ofstream(dir / "config.json") << R"({"text_config":{"rope_parameters":{
        "rope_type":"default","rope_theta":500000}}})";
    CHECK(model.open(file.string(), err));
    CHECK(!model.config().yarn && model.config().rope_freq_base == 500000);
    model.close();
    fs::remove_all(dir);
    return 0;
}

int test_split_gguf() {
    const fs::path dir = fs::current_path() / "qwen4-test-shards";
    fs::create_directories(dir);
    const fs::path s1 = dir / "qwen4test-00001-of-00002.gguf";
    const fs::path s2 = dir / "qwen4test-00002-of-00002.gguf";
    write_shard(s1, {
        {"blk.0.attn_qkv_gate.weight", uka::TensorType::Q4_K, {2048, 12288}},
        {"blk.0.ssm_beta_alpha.weight", uka::TensorType::Q4_K, {2048, 64}},
        {"blk.0.hc_attn_down_inject.weight", uka::TensorType::Q4_K, {8192, 260}},
    });
    write_shard(s2, {
        {"per_layer_token_embd.weight", uka::TensorType::IQ4_NL, {128, 16}},
        {"blk.1.hc_ffn_down_inject.weight", uka::TensorType::Q4_K, {8192, 260}},
    });

    uka::GgufModel model;
    std::string err;
    CHECK(model.open(s1.string(), err));
    const auto& cfg = model.config();
    CHECK(err.empty());
    CHECK(model.shards().size() == 2);
    CHECK(cfg.architecture == "qwen4exp");
    CHECK(cfg.raw_block_count == 41);
    CHECK(cfg.nextn_predict_layers == 1);
    CHECK(cfg.block_count == 40);
    CHECK(cfg.context_length == 1048576);
    CHECK(cfg.embedding_length == 2048);
    CHECK(cfg.head_count == 16 && cfg.head_count_kv == 2 && cfg.key_length == 256 && cfg.rope_dim == 64);
    CHECK(cfg.expert_count == 256 && cfg.expert_used_count == 8 && cfg.expert_ffn_length == 512);
    CHECK(cfg.ssm_time_step_rank == 32 && cfg.ssm_group_count == 16 && cfg.ssm_state_size == 128);
    CHECK(cfg.ssm_inner_size == 4096 && cfg.gdn_qkv_width() == 8192);
    CHECK(cfg.hc_count == 4 && cfg.hc_low_rank == 256 && cfg.hc_dim() == 8192);
    CHECK(cfg.ple_embd_len == 128 && cfg.ple_layers.size() == 1 && cfg.ple_layers[0] == 1);
    CHECK(cfg.is_ple_layer(1) && !cfg.is_ple_layer(0));
    CHECK(cfg.qsa_layer_count() == 10 && cfg.gdn_layer_count() == 30);
    CHECK(cfg.indexer_kpool == 4);
    CHECK(uka::validate_qwen4exp_config(cfg, err));

    const uka::GgufTensor* ple = model.find("per_layer_token_embd.weight");
    CHECK(ple && ple->shard_idx == 1);
    const auto& shard = model.shards()[ple->shard_idx];
    // Cache warmup never replaces foreground reads, including a cancelled
    // scan, a missing file, and a last chunk extending beyond EOF.
    std::stop_source cancelled;
    CHECK(cancelled.request_stop());
    uka::prefetch_range(cancelled.get_token(), s2.string(), 0, shard.size);
    uka::prefetch_checkpoint_file({}, s2.string() + ".missing");
    uka::prefetch_range({}, s2.string(), shard.size - 1, shard.size + 1);
    std::vector<uint8_t> table(ple->nbytes, 0x5a);
    CHECK(uka::DirectReader::read_buffered(shard.fd, table.data(), ple->data_offset, table.size()));
    CHECK(std::memcmp(ple->ptr, table.data(), table.size()) == 0);
    // Also compare nonzero header bytes and reject incomplete ranges.
    CHECK(uka::DirectReader::read_buffered(shard.fd, table.data(), 1, 15));
    CHECK(std::memcmp(static_cast<const uint8_t*>(shard.base) + 1, table.data(), 15) == 0);
    CHECK(!uka::DirectReader::read_buffered(shard.fd, table.data(), shard.size - 1, 2));
    CHECK(!uka::DirectReader::read_buffered(shard.fd, table.data(), UINT64_MAX, 1));
    uka::DirectReader direct;
    CHECK(direct.open(s2.string()));
    CHECK(!direct.read_into(table.data(), UINT64_MAX, 64u << 10));
    CHECK(!direct.read_into_mt(table.data(), INT64_MAX - 1, 64u << 20, 2));
    const auto& large = model.shards()[0];
    table.resize((4u << 20) + 17, 0x5a);
    CHECK(large.size > table.size());
    CHECK(uka::DirectReader::read_buffered(large.fd, table.data(), 1, table.size()));
    CHECK(std::memcmp(static_cast<const uint8_t*>(large.base) + 1, table.data(), table.size()) == 0);
    const uka::GgufTensor* qkv = model.find("blk.0.attn_qkv.weight");
    const uka::GgufTensor* gate = model.find("blk.0.attn_gate.weight");
    CHECK(qkv && gate && qkv->row_view && gate->row_view);
    CHECK(qkv->dims[0] == 2048 && qkv->dims[1] == 8192);
    CHECK(gate->dims[0] == 2048 && gate->dims[1] == 4096);
    CHECK(gate->ptr == qkv->ptr + qkv->nbytes);
    const uka::GgufTensor* beta = model.find("blk.0.ssm_beta.weight");
    const uka::GgufTensor* alpha = model.find("blk.0.ssm_alpha.weight");
    CHECK(beta && alpha && beta->dims[1] == 32 && alpha->dims[1] == 32);
    CHECK(alpha->ptr == beta->ptr + beta->nbytes);
    const uka::GgufTensor* down = model.find("blk.1.hc_ffn_down.weight");
    const uka::GgufTensor* inject = model.find("blk.1.hc_ffn_inject.weight");
    CHECK(down && inject && down->shard_idx == 1 && inject->shard_idx == 1);
    CHECK(down->dims[1] == 256 && inject->dims[1] == 4);

    // Optional per-shard checksum verification.
    std::string h1, h2;
    CHECK(sha256_hex(s1, h1) && sha256_hex(s2, h2));
    {
        std::ofstream f(s1.string() + ".sha256"); f << h1 << "  " << s1.filename().string() << "\n";
        std::ofstream f2(s2.string() + ".sha256"); f2 << h2 << "  " << s2.filename().string() << "\n";
    }
    uka::GgufOpenOptions opt;
    opt.verify_sha256 = true;
    uka::GgufModel verified;
    CHECK(verified.open(s1.string(), err, opt));
    {
        std::ofstream f(s2.string() + ".sha256"); f << std::string(64, '0') << "  " << s2.filename().string() << "\n";
    }
    uka::GgufModel bad;
    CHECK(!bad.open(s1.string(), err, opt));
    CHECK(err.find("SHA-256 mismatch") != std::string::npos);

    fs::remove_all(dir);
    return 0;
}

int test_embedded_mtp_audit() {
    using uka::TensorType;
    const fs::path dir = fs::current_path() / "qwen4-test-native-mtp";
    fs::create_directories(dir);
    const fs::path path = dir / "qwen4-native-mtp.gguf";
    const std::string p = "blk.40.";

    write_shard(path, {
        {p + "nextn.eh_proj.weight",      TensorType::Q5_K, {4096, 2048}},
        {p + "nextn.enorm.weight",        TensorType::F32,  {2048}},
        {p + "nextn.hnorm.weight",        TensorType::F32,  {8192}},
        {p + "nextn.hc_head_norm.weight", TensorType::F32,  {8192}},
        {p + "nextn.hc_head_down.weight", TensorType::Q5_K, {8192, 256}},
        {p + "nextn.hc_head_up.weight",   TensorType::Q5_K, {256, 8192}},

        {p + "hc_attn_norm.weight",       TensorType::F32,  {8192}},
        {p + "hc_attn_down_inject.weight",TensorType::Q5_K, {8192, 260}},
        {p + "hc_attn_up.weight",         TensorType::Q5_K, {256, 8192}},
        {p + "attn_q.weight",             TensorType::Q5_K, {2048, 8192}},
        {p + "attn_k.weight",             TensorType::Q5_K, {2048, 512}},
        {p + "attn_v.weight",             TensorType::Q5_K, {2048, 512}},
        {p + "attn_output.weight",        TensorType::Q5_K, {4096, 2048}},
        {p + "attn_q_norm.weight",        TensorType::F32,  {256}},
        {p + "attn_k_norm.weight",        TensorType::F32,  {256}},

        {p + "hc_ffn_norm.weight",        TensorType::F32,  {8192}},
        {p + "hc_ffn_down_inject.weight", TensorType::Q5_K, {8192, 260}},
        {p + "hc_ffn_up.weight",          TensorType::Q5_K, {256, 8192}},
        {p + "ffn_gate_inp.weight",       TensorType::F32,  {2048, 256}},
        {p + "ffn_gate_inp_shexp.weight", TensorType::F32,  {2048}},
        {p + "ffn_gate_shexp.weight",     TensorType::Q5_K, {2048, 512}},
        {p + "ffn_up_shexp.weight",       TensorType::Q5_K, {2048, 512}},
        {p + "ffn_down_shexp.weight",     TensorType::Q5_K, {512, 2048}},
        {p + "ffn_gate_exps.weight",      TensorType::Q5_K, {2048, 512, 256}},
        {p + "ffn_up_exps.weight",        TensorType::Q5_K, {2048, 512, 256}},
        {p + "ffn_down_exps.weight",      TensorType::Q5_K, {512, 2048, 256}},

        {p + "indexer.q_proj.weight",     TensorType::BF16, {2048, 512}},
        {p + "indexer.k_proj.weight",     TensorType::BF16, {2048, 128}},
        {p + "indexer.q_norm.weight",     TensorType::F32,  {128}},
        {p + "indexer.k_norm.weight",     TensorType::F32,  {128}},
    });

    uka::GgufModel model;
    std::string err;
    CHECK(model.open(path.string(), err));
    CHECK(model.config().block_count == 40 && model.config().raw_block_count == 41);

    const uka::GgufTensor* attn_down = model.find(p + "hc_attn_down.weight");
    const uka::GgufTensor* attn_inject = model.find(p + "hc_attn_inject.weight");
    CHECK(attn_down && attn_inject && attn_down->row_view && attn_inject->row_view);
    CHECK(attn_down->dims[0] == 8192 && attn_down->dims[1] == 256);
    CHECK(attn_inject->dims[0] == 8192 && attn_inject->dims[1] == 4);
    const uka::GgufTensor* idx_q = model.find(p + "indexer.q_proj.weight");
    const uka::GgufTensor* idx_k = model.find(p + "indexer.k_proj.weight");
    CHECK(idx_q && idx_k);
    CHECK(idx_q->dims[1] == model.config().indexer_q_width());
    CHECK(idx_k->dims[1] == model.config().indexer_key_length);

    std::vector<TestTensor> standalone;
    const auto requirements = uka::standalone_mtp_requirements(model.config());
    CHECK(requirements.size() == 28);
    for (const auto& req : requirements) standalone.push_back({req.name, req.type, req.dims});
    const auto legacy = dir / "standalone.gguf";
    write_shard(legacy, standalone);
    uka::GgufModel draft;
    CHECK(draft.open(legacy.string(), err));
    CHECK(uka::audit_standalone_mtp(draft, model.config(), err));
    for (const auto& req : requirements) {
        const auto good = *draft.find(req.name);
        auto bad = good;
        --bad.ndims;
        CHECK(!req.matches(bad));
        bad = good;
        bad.type = TensorType::Q8_0;
        CHECK(!req.matches(bad));
        bad = good;
        --bad.dims[0];
        CHECK(!req.matches(bad));
        bad = good;
        --bad.nbytes;
        CHECK(!req.matches(bad));
    }
    auto wrong = model.config();
    wrong.embedding_length *= 2;
    CHECK(!uka::audit_standalone_mtp(draft, wrong, err));
    err.clear();

    uka::EmbeddedMtpAudit audit;
    CHECK(uka::audit_embedded_mtp(model, audit, err));
    CHECK(err.empty());
    CHECK(audit.layer == 40);
    CHECK(audit.hidden == 2048);
    CHECK(audit.hc_streams == 4 && audit.hc_width == 8192 && audit.hc_low_rank == 256);
    CHECK(audit.experts == 256 && audit.experts_per_token == 8 && audit.expert_ffn == 512);
    CHECK(audit.requirements.size() == 28);
    CHECK(audit.logical_tensor_bytes > 0);
    CHECK(audit.has_sparse_indexer);

    // Optional real-model audit (read-only): the CI/unit fixture above is sparse,
    // while this path validates the shipped 2-shard Qwen4-35B-A3B tensor table.
    if (const char* real = std::getenv("UKA_QWEN4_GGUF"); real && *real) {
        uka::GgufModel real_model;
        CHECK(real_model.open(real, err));
        uka::EmbeddedMtpAudit real_audit;
        CHECK(uka::audit_embedded_mtp(real_model, real_audit, err));
        CHECK(real_audit.layer == 40 && real_audit.hidden == 2048);
        CHECK(real_audit.hc_streams == 4 && real_audit.hc_width == 8192);
        CHECK(real_audit.experts == 256 && real_audit.experts_per_token == 8);
        CHECK(real_audit.has_sparse_indexer);
    }

    fs::remove_all(dir);
    return 0;
}

int test_output_head() {
    using uka::TensorType;
    const auto dir = fs::current_path() / "qwen4-test-head";
    fs::create_directories(dir);
    const auto base_path = dir / "base.gguf";
    const auto head_path = dir / "head.gguf";

    auto base_meta = qwen4_metadata();
    putstr(base_meta, "tokenizer.ggml.tokens");
    put32(base_meta, GGUF_ARRAY);
    put32(base_meta, GGUF_STRING);
    put64(base_meta, 2);
    putstr(base_meta, "a");
    putstr(base_meta, "b");
    write_shard(base_path, {
        {"output.weight", TensorType::Q8_0, {2048, 2}},
        {"token_embd.weight", TensorType::Q8_0, {2048, 2}},
    }, base_meta, 34);
    uka::GgufModel base, head;
    std::string err;
    CHECK(base.open(base_path.string(), err));
    const auto* base_output = base.find("output.weight");
    const auto* embedding = base.find("token_embd.weight");
    CHECK(base_output && embedding);

    std::vector<uint8_t> metadata;
    write_string_kv(metadata, "uka.output_head.tokenizer_sha256",
                    "cf6ab613e3942391f88ed698557e1680f160bd10e88c6b668c50360c10930e2b");
    const std::vector<TestTensor> valid = {{"output.weight", TensorType::Q6_K, {2048, 2}}};
    write_shard(head_path, valid, metadata, 1);
    CHECK(head.open_output_head(head_path.string(), base, 2, err));
    CHECK(head.find("output.weight")->type == TensorType::Q6_K);
    CHECK(head.find("output.weight")->ptr != base_output->ptr);
    CHECK(base.find("output.weight") == base_output && base.find("token_embd.weight") == embedding);
    CHECK(!head.find("token_embd.weight"));
    CHECK(!head.open_output_head(head_path.string(), base, 3, err));
    CHECK(err.find("vocabulary") != std::string::npos && head.shards().empty());

    write_shard(head_path, valid, {}, 0);
    CHECK(head.open_output_head(head_path.string(), base, 2, err)); // third-party head
    head.close();
    metadata.clear();
    write_string_kv(metadata, "uka.output_head.tokenizer_sha256", std::string(64, '0'));
    write_shard(head_path, valid, metadata, 1);
    CHECK(!head.open_output_head(head_path.string(), base, 2, err));
    CHECK(err.find("fingerprint mismatch") != std::string::npos);

    write_shard(head_path, {{"output.weight", TensorType::Q6_K, {256, 2}}}, {}, 0);
    CHECK(!head.open_output_head(head_path.string(), base, 2, err));
    CHECK(err.find("shape") != std::string::npos);
    write_shard(head_path, {{"output.weight", TensorType::IQ4_XS, {2048, 2}}}, {}, 0);
    CHECK(!head.open_output_head(head_path.string(), base, 2, err));
    CHECK(err.find("quantization") != std::string::npos);
    CHECK(!head.open_output_head(base_path.string(), base, 2, err));
    CHECK(err.find("exactly one") != std::string::npos);

    write_shard(head_path, valid, {}, 0);
    fs::resize_file(head_path, 64);
    CHECK(!head.open_output_head(head_path.string(), base, 2, err));
    CHECK(head.shards().empty());

    fs::remove_all(dir);
    return 0;
}

int test_tree_indexer_layout() {
    constexpr size_t nodes = 16;
    const auto split = uka::tree_indexer_layout(true, 4, 128, nodes);
    CHECK(split.q_rows == 512 && split.k_rows == 128);
    CHECK(split.q_node_stride == 512 && split.k_node_stride == 128);
    CHECK(split.k_base_offset == nodes * 512);
    CHECK(split.total_elements == nodes * 640);
    CHECK(uka::tree_indexer_q_offset(split, nodes - 1) + split.q_rows == split.k_base_offset);
    CHECK(uka::tree_indexer_k_offset(split, nodes - 1) + split.k_rows == split.total_elements);

    const auto fused = uka::tree_indexer_layout(false, 4, 128, nodes);
    CHECK(fused.q_rows == 512 && fused.k_rows == 128);
    CHECK(fused.q_node_stride == 640 && fused.k_node_stride == 640);
    CHECK(fused.k_base_offset == 512);
    CHECK(fused.total_elements == nodes * 640);
    CHECK(uka::tree_indexer_k_offset(fused, nodes - 1) + fused.k_rows == fused.total_elements);
    return 0;
}

int test_placement() {
    uka::Qwen4ExpConfig cfg;
    cfg.block_count = 40;
    cfg.raw_block_count = 41;
    cfg.nextn_predict_layers = 1;
    cfg.embedding_length = 2048;
    cfg.expert_count = 256;
    cfg.expert_used_count = 8;
    cfg.expert_ffn_length = 512;
    cfg.shared_ffn_length = 512;
    cfg.ssm_time_step_rank = 32;
    cfg.ssm_inner_size = 4096;
    cfg.hc_low_rank = 256;
    cfg.ple_layers = {1};
    cfg.ple_embd_len = 128;
    cfg.ple_layer_multipliers = {1, 2, 3};
    cfg.ple_head_offsets.assign(16, 0);
    cfg.ple_head_vocab_sizes.assign(16, 10000000);
    std::string err;
    CHECK(uka::validate_qwen4exp_config(cfg, err));

    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    uka::Qwen4TensorFootprint fp;
    fp.dense_bytes = static_cast<uint64_t>(8.0 * gib);
    fp.expert_bytes = static_cast<uint64_t>(12.5 * gib);
    fp.token_embd_bytes = static_cast<uint64_t>(0.3 * gib);
    fp.output_bytes = static_cast<uint64_t>(0.9 * gib);
    fp.ple_bytes = static_cast<uint64_t>(10.7 * gib);
    auto plan = uka::plan_qwen4exp_placement(cfg, fp);
    CHECK(plan.all_experts_r9700);
    CHECK(plan.hot_experts_per_layer == 256);
    CHECK(plan.ple_in_uma);
    CHECK(plan.uma_expert_bytes == 0);
    CHECK(plan.uma_total_bytes == fp.ple_bytes);

    fp.expert_bytes = static_cast<uint64_t>(70.0 * gib);
    plan = uka::plan_qwen4exp_placement(cfg, fp);
    CHECK(!plan.all_experts_r9700);
    CHECK(plan.hot_experts_per_layer < 256);
    CHECK(plan.uma_expert_bytes > 0);
    return 0;
}

int test_router() {
    std::vector<float> logits(256, -20.0f);
    for (int i = 0; i < 8; ++i) logits[20 + i * 7] = float(8 - i);
    auto picks = uka::router_topk_host(logits.data(), 256, 8);
    CHECK(picks.size() == 8);
    float sum = 0.0f;
    int last = -1;
    for (size_t i = 0; i < picks.size(); ++i) {
        CHECK(picks[i].id == 20 + int(i) * 7);
        CHECK(picks[i].id > last);
        last = picks[i].id;
        sum += picks[i].weight;
    }
    CHECK(std::fabs(sum - 1.0f) < 2e-6f);
    // Exact ties choose the lower expert index deterministically.
    std::vector<float> ties(256, 0.0f);
    picks = uka::router_topk_host(ties.data(), 256, 8);
    for (int i = 0; i < 8; ++i) CHECK(picks[i].id == i);
    return 0;
}

} // namespace

int main() {
    if (int rc = test_rope_sources()) return rc;
    if (int rc = test_split_gguf()) return rc;
    if (int rc = test_embedded_mtp_audit()) return rc;
    if (int rc = test_output_head()) return rc;
    if (int rc = test_tree_indexer_layout()) return rc;
    if (int rc = test_placement()) return rc;
    if (int rc = test_router()) return rc;
    std::puts("uka-gguf-qwen4-test: PASS");
    return 0;
}
