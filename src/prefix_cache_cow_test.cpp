#include "uka/checkpoint_disk.hpp"
#include "uka/rope.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using namespace uka;
    namespace fs = std::filesystem;
    constexpr size_t page = CheckpointBlob::page_bytes;
    constexpr size_t stride = 3 * page;
    std::vector<uint8_t> device(2 * stride);
    for (size_t i = 0; i < device.size(); ++i) device[i] = uint8_t(i * 17 + i / page);
    size_t transferred = 0;
    auto read = [&](size_t h, size_t off, uint8_t* dst, size_t n) {
        std::copy_n(device.data() + h * stride + off, n, dst);
        transferred += n;
        return true;
    };
    auto write = [&](size_t h, size_t off, const uint8_t* src, size_t n) {
        std::copy_n(src, n, device.data() + h * stride + off);
        transferred += n;
        return true;
    };
    CheckpointBlob base{"k[0]", {}};
    CHECK(base.capture(2, page + 7, nullptr, read));
    CHECK(transferred == 2 * (page + 7));
    auto a = base;
    transferred = 0;
    CHECK(a.capture(2, 2 * page + 3, &base, read));
    CHECK(transferred == 2 * (page - 4));
    CHECK(a.pages[0] == base.pages[0] && a.pages[3] == base.pages[2]);
    CHECK(a.pages[1] != base.pages[1] && base.pages[1]->size() == 7);
    auto original = device;
    device[page + 7] ^= 255;
    auto b = base;
    CHECK(b.capture(2, page + 8, &base, read));
    CHECK((*a.pages[1])[7] != (*b.pages[1])[7]);
    transferred = 0;
    CHECK(a.restore(&b, write));
    CHECK(device == original && transferred == 2 * (page + 3));
    transferred = 0;
    CHECK(a.restore(&a, write) && transferred == 0);
    // Same length, one overwritten page in the second head.
    auto fork = a;
    device[stride + page] ^= 1;
    const uint8_t dirty[] = {0, 0, 0, 0, 1, 0};
    CHECK(fork.capture(2, a.head_bytes, &a, read, dirty) && transferred == page);
    CHECK(fork.pages[4] != a.pages[4] && fork.pages[5] == a.pages[5]);
    CHECK(a.restore(&fork, write) && transferred == 2 * page && device == original);
    transferred = 0;
    auto bad = a;
    bad.pages.pop_back();
    CHECK(!bad.restore(nullptr, write) && transferred == 0);
    CHECK(!fork.capture(2, page, nullptr, [](auto...) { return false; }));
    CHECK(fork.valid() && fork.pages[4] != a.pages[4]);

    std::string root = "cow-XXXXXX";
    CHECK(mkdtemp(root.data()));
    const auto model = root + "/model";
    std::ofstream(model) << "test";
    RopeConfig rope;
    auto id = [&](const char* version) {
        return checkpoint_identity({model}, rope.rope_tag() + "/template:" + version);
    };
    const auto identity = id("v1"), other_template = id("v2");
    ++rope.original_context;
    const auto other_rope = id("v1");
    CHECK(!identity.empty() && !other_rope.empty() && !other_template.empty());

    SequenceCheckpoint parent;
    parent.cache_identity = identity;
    parent.key = "auto:parent";
    parent.tokens = {1, 2};
    parent.cur_pos = 2;
    parent.next_token_hint = 3;
    parent.alignment_boundary = true;
    parent.blobs = {base};
    auto child = parent;
    child.key = "auto:child";
    child.tokens.push_back(3);
    child.cur_pos = 3;
    child.alignment_boundary = false;
    child.decode_produced = true;
    child.blobs = {a};
    {
        CheckpointStore store(2 * page + 14 + a.size() - 2 * page + 20, 2);
        CHECK(store.put(parent) && store.put(child) && store.size() == 2);
        CHECK(store.total_bytes() == store.max_bytes());
        for (const auto& wrong : {other_template, other_rope}) {
            size_t hit = 0;
            CHECK(!store.best_prefix_match(child.tokens, hit, wrong) && !hit);
        }
        CHECK(store.erase(parent.key) && store.total_bytes() == a.size() + 12);
        CHECK(store.erase(child.key) && !store.total_bytes());
        auto unique = child;
        unique.blobs[0].pages[0] = std::make_shared<const std::vector<uint8_t>>(page, 77);
        std::weak_ptr<const std::vector<uint8_t>> weak = unique.blobs[0].pages[0];
        CHECK(store.put(std::move(unique)) && weak.use_count() == 1);
        store.clear();
        CHECK(weak.expired());
    }

    child.ple_prev[0] = 17;
    child.ple_prev[1] = 33;
    child.decode_index_valid = false;
    for (auto name : {"gdn_state[0]", "gdn_conv[0]", "ple_hist", "idx_k[0]", "twx_mean[0]",
                      "twx_code[0]", "mtp_hidden"}) {
        child.blobs.push_back({name, {uint8_t(child.blobs.size()), 0, 128, 255, 0, 0, 192, 127}});
    }
    for (auto name : {"mtp_k", "mtp_v"}) {
        CheckpointBlob kv{name, {}};
        device[0]++;
        CHECK(kv.capture(2, 64, nullptr, read));
        child.blobs.push_back(std::move(kv));
    }
    CheckpointDisk disk;
    const auto dir = fs::path(root) / "cache";
    const auto budget = 5 * page;
    CHECK(disk.open(dir, budget, identity, 16));
    CHECK(disk.save(parent, true));
    const auto before = disk.total_bytes();
    CHECK(disk.save(child, true) && disk.entry_count() == 2);
    CHECK(disk.total_bytes() - before < 3 * page);
    auto warm = disk.best_prefix(child.tokens, 0, 1, true);
    CHECK(warm && warm->blobs[0].pages[0] == base.pages[0]);
    for (const auto& wrong : {other_template, other_rope}) {
        CHECK(disk.open(dir, budget, wrong, 16));
        CHECK(!disk.best_prefix(child.tokens, 0, 1, true) && !disk.save(child, true));
    }
    CHECK(disk.open(dir, budget, identity, 16));
    auto cold = disk.best_prefix(child.tokens, 0, 1, true);
    CHECK(cold && cold->tokens == child.tokens && !cold->decode_index_valid);
    CHECK(cold->ple_prev[0] == 17 && cold->ple_prev[1] == 33);
    CHECK(cold->blobs.size() == child.blobs.size());
    for (const auto& expected : child.blobs) {
        const auto* got = cold->blob(expected.name);
        CHECK(got && got->bytes == expected.bytes && got->heads == expected.heads);
        CHECK(got->pages.size() == expected.pages.size());
        for (size_t i = 0; i < got->pages.size(); ++i) CHECK(*got->pages[i] == *expected.pages[i]);
    }
    auto ancestor = disk.best_prefix(parent.tokens, 0, 1, true);
    CHECK(ancestor && ancestor->blobs[0].pages[0] == cold->blobs[0].pages[0]);
    // Force pruning of the older manifest. The child's shared pages survive.
    CHECK(disk.save(child, true));
    fs::last_write_time(dir / ancestor->key.substr(5), fs::file_time_type::clock::now() - std::chrono::hours(1));
    const auto single_budget = disk.total_bytes() - 14 - 1;
    CHECK(disk.open(dir, single_budget, identity, 16) && disk.entry_count() == 1);
    CHECK(disk.best_prefix(child.tokens, 2, 1, true));
    CHECK(disk.open(dir, budget, identity, 16) && disk.save(parent, true));
    disk.close();
    bool corrupted = false;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() == ".upage" && entry.file_size() == 3) {
            std::ofstream(entry.path(), std::ios::binary) << "bad";
            corrupted = true;
            break;
        }
    }
    CHECK(corrupted && disk.open(dir, budget, identity, 16));
    auto fallback = disk.best_prefix(child.tokens, 0, 1, true);
    CHECK(fallback && fallback->tokens == parent.tokens);
    CHECK(disk.save(child, true) && disk.open(dir, budget, identity, 16));
    CHECK(disk.best_prefix(child.tokens, 2, 1, true));
    CHECK(disk.clear() && disk.total_bytes() == 0);
    CheckpointBlob empty{"mtp_k", {}};
    CHECK(empty.capture(2, 0, nullptr, read));
    parent.blobs = {empty};
    CHECK(disk.save(parent, true) && disk.open(dir, budget, identity, 16));
    auto first = disk.best_prefix(parent.tokens, 0, 1, true);
    CHECK(first && first->blobs[0].heads == 2 && first->blobs[0].pages.empty());
    CHECK(disk.clear());
    for (const auto& entry : fs::directory_iterator(dir)) CHECK(entry.path().extension() != ".upage");
    disk.close();
    fs::remove_all(root);
    return 0;
}
