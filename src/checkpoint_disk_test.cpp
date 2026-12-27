#include "uka/checkpoint_disk.hpp"
#include "uka/env_flags.hpp"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <fcntl.h>
#include <sys/stat.h>

namespace fs = std::filesystem;
using namespace uka;

static void check(bool condition, const char* message) {
    if (condition) return;
    std::cerr << message << '\n';
    std::exit(1);
}

static SequenceCheckpoint checkpoint(int tag) {
    SequenceCheckpoint ck;
    ck.key = std::to_string(tag);
    ck.tokens = {tag, 2, 3, 4};
    ck.cur_pos = 4;
    ck.next_token_hint = 17;
    ck.ple_prev[0] = 10;
    ck.ple_prev[1] = 20;
    ck.kv_int8 = true;
    ck.decode_index_valid = false;
    ck.dflash_ctx_next = 4;
    ck.blobs = {{"kv", {1, 2, 0xff}}, {"gdn", {5, 6, 7, 8}}};
    return ck;
}

int main(int argc, char** argv) {
    check(argc <= 2, "usage: uka-ckpt-disk-test [WORK_DIRECTORY]");
    auto dir_string = (fs::path(argc == 2 ? argv[1] : ".") / "prefix-test-XXXXXX").string();
    check(mkdtemp(dir_string.data()) != nullptr, "create test directory");
    const fs::path dir(dir_string);
    const auto root = dir / "disk";
    const auto model = (dir / "test-model.gguf").string();
    std::ofstream(model, std::ios::binary) << "weights and tokenizer";
    // The environment scan must not distinguish an implicit default from explicit ON.
    for (auto key : {PrefillWmma::mix_key, PrefillWmma::int8_key, PrefillWmma::gguf_key}) {
        unsetenv(key);
        check(PrefillWmma::is_setting(std::string(key) + "=1"), "skip raw WMMA setting");
        check(!PrefillWmma::is_setting(std::string(key) + "_OTHER=1"), "retain other settings");
    }
    auto mode_id = [&](bool mix) {
        return checkpoint_identity({model}, PrefillWmma::from_env(mix, !mix).checkpoint_tag());
    };
    const auto mix_on = mode_id(true), gguf_on = mode_id(false);
    check(!mix_on.empty() && !gguf_on.empty() && !PrefillWmma::from_env(false, false).gguf_stage2,
          "WMMA defaults scoped to 35B");
    for (auto key : {PrefillWmma::mix_key, PrefillWmma::int8_key, PrefillWmma::gguf_key}) {
        const bool mix = key != PrefillWmma::gguf_key;
        const auto& enabled = mix ? mix_on : gguf_on;
        for (auto value : {"1", "", "00"}) {
            setenv(key, value, 1);
            check(mode_id(mix) == enabled, "nonzero WMMA setting shares default identity");
        }
        setenv(key, "0", 1);
        check(mode_id(mix) != enabled, "disabled WMMA changes checkpoint identity");
        check(mode_id(!mix) == (mix ? gguf_on : mix_on), "other backend identity unchanged");
        unsetenv(key);
    }
    const auto identity = checkpoint_identity({model}, "layout");
    std::ofstream(model, std::ios::binary | std::ios::app) << 'x';
    const auto other_identity = checkpoint_identity({model}, "layout");
    check(!identity.empty() && !other_identity.empty() && identity != other_identity,
          "model/tokenizer identity covers file contents");
    const auto head_a = (dir / "native-head-a.gguf").string();
    const auto head_b = (dir / "native-head-b.gguf").string();
    std::ofstream(head_a, std::ios::binary) << "external output head A";
    std::ofstream(head_b, std::ios::binary) << "external output head B";
    const auto no_head_identity = checkpoint_identity({model}, "layout-native-head");
    const auto head_a_identity = checkpoint_identity({model, head_a}, "layout-native-head");
    const auto head_b_identity = checkpoint_identity({model, head_b}, "layout-native-head");
    check(!no_head_identity.empty() && !head_a_identity.empty() && !head_b_identity.empty() &&
          no_head_identity != head_a_identity && head_a_identity != head_b_identity,
          "native-head file presence and contents change checkpoint identity");
    check(identity == "9575bd281455b89cc7b022a0fae30a140d3b755b1d0347b18c399a87e90f35d9",
          "checkpoint identity remains regression-compatible");

    const std::string cache_contents = "cache regression fixture";
    const auto cache_model = (dir / "cache-model.bin").string();
    {
        std::ofstream out(cache_model, std::ios::binary);
        out << cache_contents;
    }
    CheckpointIdentityOptions cache_options;
    cache_options.use_cache = true;
    cache_options.cache_dir = dir / "identity-cache";
    CheckpointIdentityStats stats;
    const auto cached_identity = checkpoint_identity({cache_model}, "layout-v1", cache_options, &stats);
    check(cached_identity == "43452c952a252cd219ef4cda32e9e79bf50d6ec7f7b1485b97edb5d3081c5483",
          "cached checkpoint identity remains regression-compatible");
    check(stats.files == 1 && stats.cache_hits == 0 && stats.cache_misses == 1 &&
          stats.bytes_hashed == cache_contents.size(), "cold identity cache miss hashes the file");
    auto repeat_identity = checkpoint_identity({cache_model}, "layout-v1", cache_options, &stats);
    check(repeat_identity == cached_identity && stats.cache_hits == 1 && stats.cache_misses == 0 &&
          stats.bytes_hashed == 0, "warm identity cache hit avoids file reads");

    {
        std::ofstream out(cache_model, std::ios::binary | std::ios::app);
        out << 'x';
    }
    const auto size_identity = checkpoint_identity({cache_model}, "layout-v1", cache_options, &stats);
    check(!size_identity.empty() && size_identity != cached_identity && stats.cache_hits == 0 &&
          stats.cache_misses == 1 && stats.bytes_hashed == cache_contents.size() + 1,
          "size change invalidates identity cache");

    struct stat cache_stat {};
    check(::stat(cache_model.c_str(), &cache_stat) == 0, "stat cache fixture");
    timespec times[2] = {cache_stat.st_atim, cache_stat.st_mtim};
    times[1].tv_sec += 2;
    check(::utimensat(AT_FDCWD, cache_model.c_str(), times, 0) == 0, "change cache fixture mtime");
    const auto mtime_identity = checkpoint_identity({cache_model}, "layout-v1", cache_options, &stats);
    check(mtime_identity == size_identity && stats.cache_hits == 0 && stats.cache_misses == 1,
          "mtime-only change invalidates cache without changing content identity");
    repeat_identity = checkpoint_identity({cache_model}, "layout-v1", cache_options, &stats);
    check(repeat_identity == mtime_identity && stats.cache_hits == 1 && stats.cache_misses == 0,
          "mtime-refreshed entry becomes warm");

    const auto extra_file = (dir / "identity-extra.bin").string();
    {
        std::ofstream out(extra_file, std::ios::binary);
        out << "extra shard";
    }
    const auto multi_identity = checkpoint_identity({cache_model, extra_file}, "layout-v1",
                                                    cache_options, &stats);
    check(!multi_identity.empty() && multi_identity != mtime_identity && stats.cache_hits == 1 &&
          stats.cache_misses == 1, "file addition changes identity and only hashes the new file");

    const auto replacement = (dir / "cache-model-replacement.bin").string();
    {
        std::ofstream out(replacement, std::ios::binary);
        out << cache_contents << 'x';
    }
    std::error_code rename_ec;
    fs::rename(replacement, cache_model, rename_ec);
    check(!rename_ec, "replace cache fixture");
    const auto replaced_identity = checkpoint_identity({cache_model}, "layout-v1", cache_options, &stats);
    check(replaced_identity == mtime_identity && stats.cache_hits == 0 && stats.cache_misses == 1,
          "file replacement invalidates cache through inode/metadata key");

    const auto warm_start = std::chrono::steady_clock::now();
    repeat_identity = checkpoint_identity({cache_model}, "layout-v1", cache_options, &stats);
    const double warm_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - warm_start).count();
    check(repeat_identity == replaced_identity && stats.cache_hits == 1 && stats.cache_misses == 0 &&
          stats.bytes_hashed == 0 && warm_ms < 1000.0,
          "warm persistent identity computation completes in milliseconds");

    // These sizes deliberately schedule in a different order from the
    // model manifest. The repeated path must contribute its digest twice.
    std::vector<std::string> shards;
    uint64_t total_bytes = 0;
    for (int id : {3, 9, 2, 7}) {
        auto file = (dir / ("part-" + std::to_string(id))).string();
        const size_t n = (1u << 20) + id * 103;
        std::ofstream(file, std::ios::binary) << std::string(n, char(id));
        total_bytes += n;
        shards.push_back(file);
    }
    shards.push_back(shards.front());
    const auto multi = checkpoint_identity(shards, "shard-set-v1", cache_options, &stats);
    check(multi == "15a1acf949f96e39a589aa9dd7077c66c98c8c80a3fe989f38534e0cfd1cc08e" &&
          stats.files == 5 && stats.cache_misses == 4 && stats.cache_hits == 1 &&
          stats.bytes_hashed == total_bytes, "concurrent shard reads preserve manifest order");
    std::swap(shards[1], shards[3]);
    const auto swapped = checkpoint_identity(shards, "shard-set-v1", cache_options, &stats);
    check(!swapped.empty() && swapped != multi && stats.cache_hits == shards.size() &&
          !stats.bytes_hashed, "warm identity still depends on shard order");
    std::swap(shards[1], shards[3]);
    std::ofstream(shards[2], std::ios::binary | std::ios::app) << 'z';
    std::ofstream(shards[3], std::ios::binary | std::ios::app) << 'x';
    const auto mixed = checkpoint_identity(shards, "shard-set-v1", cache_options, &stats);
    check(!mixed.empty() && mixed != multi && stats.cache_hits == 3 && stats.cache_misses == 2 &&
          stats.bytes_hashed == (2u << 20) + 9 * 103 + 2, "mixed hits read only changed shards");
    shards.push_back((dir / "absent-shard").string());
    check(checkpoint_identity(shards, "shard-set-v1", cache_options).empty(),
          "a missing shard invalidates the entire manifest");

    const auto a = checkpoint(1);
    const auto b = checkpoint(11);
    CheckpointStore ram(1024, 1);
    check(ram.put(a) && ram.put(b), "RAM-only put");
    size_t hit = 99;
    check(!ram.best_prefix_match(a.tokens, hit) && hit == 0 && !fs::exists(root),
          "disk off retains RAM-only eviction");
    ram.clear();

    CheckpointDisk disk;
    check(disk.open(root, 4096, identity, 64), "open disk");
    {
        CheckpointDisk concurrent;
        check(!concurrent.open(root, 4096, identity, 64), "reject concurrent writer");
    }
    ram.on_evict([&](const auto& victim) { check(disk.save(victim, true), "spill RAM victim"); });
    check(ram.put(a) && ram.put(b) && !ram.find(a.key), "RAM eviction spills a");
    ram.on_evict({});
    check(disk.entry_count() == 1 && disk.total_bytes() > 0 && disk.budget_bytes() == 4096,
          "disk occupancy introspection");
    check(disk.longest_prefix_overlap({1, 2, 3, 9}) == 3 &&
          disk.longest_prefix_overlap({9, 1}) == 0,
          "disk prefix-overlap introspection");
    auto restored = disk.best_prefix(a.tokens, 0, 4, true);
    check(restored && restored->tokens == a.tokens && restored->next_token_hint == a.next_token_hint,
          "disk exact match");
    check(!disk.best_prefix({1, 2, 9, 4}, 0, 4, true), "divergent prefix");
    check(!disk.best_prefix(a.tokens, 4, 4, true), "RAM/live wins a tie");
    check(!disk.best_prefix(a.tokens, 0, 4, false), "exact match requires eligible hint");
    check(!disk.best_prefix({1, 2, 3, 4, 5}, 0, 8, true), "alignment enforced");
    check(disk.best_prefix({1, 2, 3, 4, 5}, 0, 4, false).has_value(), "strict continuation");

    disk.close();
    const auto incomplete = root / ".uka-prefix-tmp-test";
    std::ofstream(incomplete) << "interrupted write";
    check(disk.open(root, 4096, identity, 64), "rebuild after process restart");
    check(!fs::exists(incomplete), "discard incomplete write on restart");
    restored = disk.best_prefix(a.tokens, 0, 4, true);
    check(restored && restored->cur_pos == a.cur_pos && restored->kv_int8 &&
          !restored->decode_index_valid && restored->dflash_ctx_next == a.dflash_ctx_next &&
          restored->ple_prev[0] == a.ple_prev[0] && restored->ple_prev[1] == a.ple_prev[1] &&
          restored->cache_identity == identity &&
          restored->blobs.size() == a.blobs.size(), "metadata survives restart");
    for (size_t i = 0; i < a.blobs.size(); ++i)
        check(restored->blobs[i].name == a.blobs[i].name &&
              restored->blobs[i].bytes == a.blobs[i].bytes, "opaque GPU state byte parity");
    const auto promoted_key = restored->key;
    check(ram.put(std::move(*restored)) && ram.find(promoted_key), "disk to RAM promotion");

    fs::path file;
    for (const auto& entry : fs::directory_iterator(root))
        if (entry.path().extension() == ".uckp") file = entry.path();
    std::ifstream in(file, std::ios::binary);
    const std::string original{std::istreambuf_iterator<char>(in), {}};
    check(!original.empty(), "find saved checkpoint");
    auto write = [&](const std::string& bytes) {
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), bytes.size());
        out.close();
        check(out.good(), "write test mutation");
    };
    auto reject = [&](const char* why) {
        disk.close();
        check(disk.open(root, 4096, identity, 64), "reopen mutated checkpoint");
        check(!disk.best_prefix(a.tokens, 0, 4, true), why);
        check(!disk.best_prefix({1, 2, 3, 4, 5}, 0, 4, true), why);
    };
    for (size_t i = 0; i < original.size(); ++i) {
        auto corrupt = original;
        corrupt[i] ^= 1;
        write(corrupt);
        reject(i == 8 ? "reject mismatched format version" : "reject flipped byte");
        write(original.substr(0, i));
        reject("reject truncation");
    }
    write(original + 'x');
    reject("reject trailing data");
    write(original);
    disk.close();
    check(disk.open(root, 4096, other_identity, 64) &&
          !disk.best_prefix(a.tokens, 0, 4, true), "reject incompatible model/tokenizer identity");
    disk.close();
    check(disk.open(root, original.size(), identity, 64), "open one-file budget");
    check(disk.save(b, true) && !disk.best_prefix(a.tokens, 0, 4, true) &&
          disk.best_prefix(b.tokens, 0, 4, true).has_value(), "disk budget evicts old entry");
    disk.close();

    auto boundary = checkpoint(21);
    boundary.tokens = {21, 2, 3, 4, 5};
    boundary.cur_pos = 5;
    boundary.fixed_prefix_boundary = true;
    boundary.decode_produced = true;
    check(disk.open(root, 4096, identity, 64), "reopen boundary metadata disk");
    check(disk.save(boundary, true), "save fixed/decode boundary metadata");
    disk.close();
    check(disk.open(root, 4096, identity, 64), "rebuild fixed/decode boundary metadata");
    restored = disk.best_prefix({21, 2, 3, 4, 5, 6}, 0, 4, false);
    check(restored && restored->fixed_prefix_boundary && restored->decode_produced,
          "unaligned fixed/decode boundary metadata survives restart and remains reusable");
    disk.close();

    CheckpointDisk negative;
    const auto mix_root = dir / "disk-mix";
    const auto mix = (dir / "model.mix").string();
    const auto ple = (dir / "ple.gguf").string();
    auto open_mix = [&] {
        negative.close();
        std::vector<std::string> files;
        std::string config;
        append_mix_identity(files, config, mix, ple);
        const auto id = checkpoint_identity(files, config);
        check(!id.empty() && negative.open(mix_root, 4096, id, 64), "open non-TWX MIX disk");
    };
    std::ofstream(mix) << "MIX A";
    std::ofstream(ple) << "PLE A";
    open_mix();
    check(negative.save(a, true), "save MIX checkpoint");
    open_mix();
    check(negative.best_prefix(a.tokens, 0, 4, true).has_value(), "same MIX and PLE hit");
    std::ofstream(mix) << "MIX B";
    open_mix();
    check(!negative.best_prefix(a.tokens, 0, 4, true), "MIX change misses");
    std::ofstream(mix) << "MIX A";
    std::ofstream(ple) << "PLE B";
    open_mix();
    check(!negative.best_prefix(a.tokens, 0, 4, true), "PLE change misses");
    negative.close();

    const auto nohead_root = dir / "disk-nohead";
    check(negative.open(nohead_root, 4096, no_head_identity, 64), "open no-native-head disk");
    check(negative.save(a, true), "save no-native-head checkpoint");
    negative.close();
    check(negative.open(nohead_root, 4096, head_a_identity, 64) &&
          !negative.best_prefix(a.tokens, 0, 4, true),
          "reject no-native-head checkpoint when native head A is active");
    negative.close();
    check(negative.open(nohead_root, 4096, head_b_identity, 64) &&
          !negative.best_prefix(a.tokens, 0, 4, true),
          "reject no-native-head checkpoint when native head B is active");
    negative.close();
    check(negative.open(nohead_root, 4096, no_head_identity, 64) &&
          negative.best_prefix(a.tokens, 0, 4, true).has_value(),
          "matching no-native-head checkpoint remains accepted");
    negative.close();

    const auto headed_root = dir / "disk-headed";
    check(negative.open(headed_root, 4096, head_a_identity, 64), "open native-head disk");
    check(negative.save(b, true), "save native-head checkpoint");
    negative.close();
    check(negative.open(headed_root, 4096, no_head_identity, 64) &&
          !negative.best_prefix(b.tokens, 0, 4, true),
          "reject native-head checkpoint when no native head is active");
    negative.close();
    check(negative.open(headed_root, 4096, head_b_identity, 64) &&
          !negative.best_prefix(b.tokens, 0, 4, true),
          "reject native-head checkpoint when a different native head is active");
    negative.close();
    check(negative.open(headed_root, 4096, head_a_identity, 64) &&
          negative.best_prefix(b.tokens, 0, 4, true).has_value(),
          "matching native-head checkpoint remains accepted");
    std::ofstream(headed_root / ".uka-prefix-tmp-clear-test") << "interrupted write";
    check(negative.entry_count() == 1 && negative.total_bytes() > 0,
          "disk clear starts with occupied cache");
    check(negative.clear(), "disk clear reports success");
    check(negative.entry_count() == 0 && negative.total_bytes() == 0 &&
          !fs::exists(headed_root / ".uka-prefix-tmp-clear-test"),
          "disk clear removes entry metadata and incomplete writes");
    bool any_checkpoint_file = false;
    for (const auto& entry : fs::directory_iterator(headed_root))
        any_checkpoint_file = any_checkpoint_file || entry.path().extension() == ".uckp";
    check(!any_checkpoint_file, "disk clear removes checkpoint files");
    check(negative.save(a, true) && negative.entry_count() == 1 &&
          negative.best_prefix(a.tokens, 0, 4, true).has_value(),
          "disk cache remains reusable after clear");
    negative.close();

    fs::remove_all(dir);
    std::cout << "PASS: prefix disk hierarchy, restart, corruption, budget, native-head identity and opt-in\n";
}
