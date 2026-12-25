#include "uka/checkpoint_disk.hpp"
#include "uka/gguf.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using namespace uka;
    namespace fs = std::filesystem;
    std::string dir = "rope-test-XXXXXX";
    CHECK(mkdtemp(dir.data()));
    const auto file = dir + "/config.json";
    std::ofstream(file) << R"({"text_config":{"rope_parameters":{
        "mrope_interleaved":true,"mrope_section":[11,11,10],
        "rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,
        "factor":4.0,"original_max_position_embeddings":262144}}})";
    Qwen4ExpConfig flash, gguf, qwen4;
    std::string err;
    CHECK(flash.load_rope({}, file, err));
    CHECK(flash.yarn && flash.rope_dim == 64 && flash.original_context == 262144);
    const auto p = flash.rope_params();
    CHECK(p.low == 14 && p.width == 8);
    CHECK(std::abs(p.amplitude - 1.138629436111989) < 1e-7);
    for (int i = 0; i < 32; ++i) {
        // For theta=1e7 the correction interval is [14,22].
        const double base = std::pow(1e7, -i / 32.);
        const double ref = base * (i <= 14 ? 1. : i >= 22 ? .25 : 1. - .09375 * (i - 14));
        CHECK(std::abs(p.frequency(i, 64) / ref - 1.) < 3e-7);
        for (int pos : {0, 17, 262143, 262144, 999999}) {
            float s, c;
            p.sincos(pos, i, 64, s, c);
            const double angle = float(pos) * float(ref);
            CHECK(std::abs(s - std::sin(angle) * 1.138629436111989) < 2e-5);
            CHECK(std::abs(c - std::cos(angle) * 1.138629436111989) < 2e-5);
        }
    }
    std::unordered_map<std::string, GgufMetaValue> meta{
        {"qwen4exp.rope.scaling.type", std::string("yarn")},
        {"qwen4exp.rope.scaling.factor", 4.0},
        {"qwen4exp.rope.scaling.original_context_length", uint64_t(262144)},
    };
    CHECK(gguf.load_rope(meta, "", err));
    CHECK(gguf.rope_tag() == flash.rope_tag());
    qwen4.block_count = 40;
    qwen4.embedding_length = 2048;
    qwen4.expert_count = 256;
    CHECK(qwen4.load_rope(meta, file, err));
    CHECK(!qwen4.yarn && qwen4.rope_params().amplitude == 1);
    CHECK(qwen4.rope_tag() == RopeConfig{}.rope_tag());
    for (int i = 0; i < 32; ++i)
        CHECK(qwen4.rope_params().frequency(i, 64) == powf(1e7f, -2.f * i / 64));

    std::ofstream(file) << R"({"rope_scaling":{"type":"yarn","mscale":2,"factor":4,
        "beta_fast":16,"beta_slow":2,"original_max_position_embeddings":131072}})";
    CHECK(gguf.load_rope({}, file, err));
    CHECK(gguf.beta_fast == 16 && gguf.beta_slow == 2);
    CHECK(std::abs(gguf.rope_params().amplitude - 1.277258872223978) < 1e-7);
    CHECK(gguf.load_rope({}, "", err) && !gguf.yarn);
    meta["qwen4exp.rope.scaling.factor"] = -1.;
    CHECK(!gguf.load_rope(meta, "", err));
    std::ofstream(file) << R"({"rope_parameters":{"rope_type":"yarn","factor":4}})";
    CHECK(!gguf.load_rope({}, file, err));
    std::ofstream(file) << R"({"rope_theta":"bad"})";
    CHECK(!gguf.load_rope({}, file, err));

    const auto weights = dir + "/model.gguf";
    std::ofstream(weights) << "fixed weights";
    auto key = [&](const RopeConfig& r) { return checkpoint_identity({weights}, r.rope_tag()); };
    const auto id = key(flash);
    CHECK(!id.empty() && id != key(qwen4));
    for (auto member : {&RopeConfig::factor, &RopeConfig::beta_fast, &RopeConfig::beta_slow,
                        &RopeConfig::mscale, &RopeConfig::rope_freq_base, &RopeConfig::attention_factor}) {
        auto changed = flash;
        changed.*member = std::nextafter(changed.*member, INFINITY);
        CHECK(id != key(changed));
    }
    auto changed = flash;
    ++changed.original_context;
    const auto other = key(changed);
    CHECK(!other.empty() && other != id);
    SequenceCheckpoint ck;
    ck.key = "prefix";
    ck.cache_identity = id;
    ck.tokens = {1, 2, 3, 4};
    ck.cur_pos = 4;
    ck.next_token_hint = 5;
    ck.blobs = {{"kv", {1, 2, 3}}};
    CheckpointStore store;
    CHECK(store.put(ck));
    size_t hit = 0;
    CHECK(store.best_prefix_match(ck.tokens, hit, id) && hit == 4);
    CHECK(!store.best_prefix_match(ck.tokens, hit, other) && hit == 0);
    CheckpointDisk disk;
    CHECK(disk.open(dir + "/disk", 4096, id, 64));
    CHECK(disk.save(ck, true));
    disk.close();
    CHECK(disk.open(dir + "/disk", 4096, id, 64));
    CHECK(disk.best_prefix(ck.tokens, 0, 4, true));
    disk.close();
    CHECK(disk.open(dir + "/disk", 4096, other, 64));
    CHECK(!disk.save(ck, true));
    CHECK(!disk.best_prefix(ck.tokens, 0, 4, true));
    disk.close();
    fs::remove_all(dir);
    return 0;
}
