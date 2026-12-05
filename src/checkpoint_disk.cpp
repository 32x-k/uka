#include "uka/checkpoint_disk.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <fcntl.h>
#include <string_view>
#include <openssl/evp.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace uka {
namespace fs = std::filesystem;
namespace {

constexpr uint64_t kMagic = 0x3154504b43414b55ULL;
constexpr uint32_t kVersion = 1;
constexpr size_t kDigestSize = 32;
constexpr uint32_t kMaxName = 4096;
constexpr uint32_t kMaxBlobs = 4096;
static_assert(std::endian::native == std::endian::little);

using Digest = std::array<unsigned char, kDigestSize>;
using File = std::unique_ptr<FILE, decltype(&std::fclose)>;

class Sha256 {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx_{
        EVP_MD_CTX_new(), EVP_MD_CTX_free};
    bool ok_ = ctx_ && EVP_DigestInit_ex(ctx_.get(), EVP_sha256(), nullptr) == 1;

public:
    bool add(const void* p, size_t n) {
        return ok_ = ok_ && (n == 0 || EVP_DigestUpdate(ctx_.get(), p, n) == 1);
    }
    bool finish(Digest& result) {
        return ok_ && EVP_DigestFinal_ex(ctx_.get(), result.data(), nullptr) == 1;
    }
};

std::string hex_digest(const Digest& digest) {
    std::string result;
    for (auto byte : digest) {
        constexpr char hex[] = "0123456789abcdef";
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}

File open_checkpoint(const fs::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return File(nullptr, std::fclose);
    FILE* file = fdopen(fd, "rb");
    if (!file) ::close(fd);
    return File(file, std::fclose);
}

struct Reader {
    FILE* file;
    uintmax_t left;
    Sha256 hash;
    bool bytes(void* out, size_t n) {
        if (n > left || (n && std::fread(out, 1, n, file) != n)) return false;
        left -= n;
        return hash.add(out, n);
    }
    template<class T> bool field(T& out) { return bytes(&out, sizeof(out)); }
};

struct Writer {
    FILE* file;
    Sha256 hash;
    bool bytes(const void* data, size_t n) {
        return (!n || std::fwrite(data, 1, n, file) == n) && hash.add(data, n);
    }
    template<class T> bool field(T value) { return bytes(&value, sizeof(value)); }
};

bool read_prefix(Reader& in, const std::string& identity, size_t max_tokens,
                 SequenceCheckpoint& ck) {
    uint64_t magic;
    uint32_t version, count, flags;
    std::array<char, 2 * kDigestSize> id;
    if (!in.field(magic) || magic != kMagic ||
        !in.field(version) || version != kVersion ||
        !in.bytes(id.data(), id.size()) || std::string_view(id.data(), id.size()) != identity ||
        !in.field(count) || count == 0 || count > max_tokens ||
        !in.field(flags) || flags > 3 ||
        !in.field(ck.ple_prev[0]) || !in.field(ck.ple_prev[1]) ||
        !in.field(ck.next_token_hint) || ck.next_token_hint < -1 ||
        !in.field(ck.dflash_ctx_next) || ck.dflash_ctx_next < -1 ||
        count > in.left / sizeof(int32_t)) return false;
    ck.cur_pos = static_cast<int>(count);
    ck.decode_index_valid = flags & 1;
    ck.kv_int8 = flags & 2;
    ck.tokens.resize(count);
    return in.bytes(ck.tokens.data(), ck.tokens.size() * sizeof(int32_t));
}

bool read_payload(Reader& in, SequenceCheckpoint& ck) {
    uint32_t count;
    if (!in.field(count) || count == 0 || count > kMaxBlobs) return false;
    ck.blobs.resize(count);
    for (auto& blob : ck.blobs) {
        uint32_t name_size;
        uint64_t data_size;
        if (!in.field(name_size) || name_size == 0 || name_size > kMaxName ||
            !in.field(data_size) || name_size > in.left || data_size > in.left - name_size) {
            return false;
        }
        blob.name.resize(name_size);
        blob.bytes.resize(data_size);
        if (!in.bytes(blob.name.data(), name_size) || !in.bytes(blob.bytes.data(), data_size)) {
            return false;
        }
    }
    Digest expected, actual;
    return in.left == 0 && in.hash.finish(actual) &&
           std::fread(expected.data(), 1, expected.size(), in.file) == expected.size() &&
           actual == expected && std::fgetc(in.file) == EOF && !std::ferror(in.file);
}

bool write_payload(Writer& out, const SequenceCheckpoint& ck, const std::string& identity,
                   bool allow_hint) {
    const uint32_t flags = (ck.decode_index_valid ? 1 : 0) | (ck.kv_int8 ? 2 : 0);
    if (!out.field(kMagic) || !out.field(kVersion) || !out.bytes(identity.data(), identity.size()) ||
        !out.field(uint32_t(ck.tokens.size())) || !out.field(flags) ||
        !out.field(ck.ple_prev[0]) || !out.field(ck.ple_prev[1]) ||
        !out.field(allow_hint ? ck.next_token_hint : -1) || !out.field(int32_t(ck.dflash_ctx_next)) ||
        !out.bytes(ck.tokens.data(), ck.tokens.size() * sizeof(int32_t)) ||
        !out.field(uint32_t(ck.blobs.size()))) return false;
    for (const auto& blob : ck.blobs) {
        if (!out.field(uint32_t(blob.name.size())) || !out.field(uint64_t(blob.bytes.size())) ||
            !out.bytes(blob.name.data(), blob.name.size()) ||
            !out.bytes(blob.bytes.data(), blob.bytes.size())) return false;
    }
    Digest digest;
    return out.hash.finish(digest) &&
           std::fwrite(digest.data(), 1, digest.size(), out.file) == digest.size();
}

} // namespace

std::string checkpoint_identity(const std::vector<std::string>& files, const std::string& config) {
    Sha256 identity;
    std::vector<char> buffer(1 << 20);
    for (const auto& path : files) {
        File file(std::fopen(path.c_str(), "rb"), std::fclose);
        Sha256 hash;
        if (!file) return {};
        size_t n;
        while ((n = std::fread(buffer.data(), 1, buffer.size(), file.get())) != 0) {
            if (!hash.add(buffer.data(), n)) return {};
        }
        Digest digest;
        if (std::ferror(file.get()) || !hash.finish(digest) ||
            !identity.add(digest.data(), digest.size())) return {};
    }
    Digest result;
    if (!identity.add(config.data(), config.size()) || !identity.finish(result)) return {};
    return hex_digest(result);
}

CheckpointDisk::~CheckpointDisk() { close(); }

bool CheckpointDisk::open(const fs::path& dir, size_t budget, std::string identity,
                          size_t max_tokens) {
    close();
    if (!budget || identity.size() != 2 * kDigestSize || !max_tokens || max_tokens > INT32_MAX) {
        return false;
    }
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return false;
    lock_ = ::open((dir / ".uka-prefix.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (lock_ < 0 || flock(lock_, LOCK_EX | LOCK_NB) != 0) {
        close();
        return false;
    }
    dir_ = dir;
    identity_ = std::move(identity);
    budget_ = budget;
    max_tokens_ = max_tokens;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        if (name.starts_with(".uka-prefix-tmp-")) {
            std::error_code ignored;
            fs::remove(it->path(), ignored);
            continue;
        }
        if (name.size() != 64 + 5 || !name.ends_with(".uckp") ||
            name.find_first_not_of("0123456789abcdef") != 64 ||
            !fs::is_regular_file(it->symlink_status(ec))) continue;
        Entry entry;
        entry.bytes = it->file_size(ec);
        if (ec) break;
        entry.stamp = it->last_write_time(ec);
        if (ec) break;
        auto file = open_checkpoint(it->path());
        SequenceCheckpoint ck;
        if (file && entry.bytes >= kDigestSize && entry.bytes <= budget_) {
            Reader in{file.get(), entry.bytes - kDigestSize, {}};
            if (read_prefix(in, identity_, max_tokens_, ck)) {
                entry.tokens = std::move(ck.tokens);
                entry.has_hint = ck.next_token_hint >= 0;
            }
        }
        entries_.emplace(name, std::move(entry));
    }
    if (ec) {
        close();
        return false;
    }
    prune(0, {});
    return true;
}

void CheckpointDisk::close() {
    entries_.clear();
    if (lock_ >= 0) ::close(lock_);
    lock_ = -1;
}

void CheckpointDisk::prune(uintmax_t reserve, const std::string& replacing) {
    uintmax_t total = reserve;
    for (const auto& [key, entry] : entries_) {
        if (key != replacing) total += entry.bytes;
    }
    while (total > budget_) {
        auto oldest = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->first != replacing &&
                (oldest == entries_.end() || it->second.stamp < oldest->second.stamp)) oldest = it;
        }
        if (oldest == entries_.end()) break;
        std::error_code ec;
        fs::remove(dir_ / oldest->first, ec);
        if (ec) break;
        total -= oldest->second.bytes;
        entries_.erase(oldest);
    }
}

bool CheckpointDisk::save(const SequenceCheckpoint& ck, bool allow_hint) {
    if (lock_ < 0 || ck.had_vision || !ck.continuation_safe || ck.cur_pos <= 0 ||
        ck.tokens.size() != size_t(ck.cur_pos) || ck.tokens.size() > max_tokens_ ||
        ck.blobs.empty() || ck.blobs.size() > kMaxBlobs) return false;
    const size_t token_bytes = ck.tokens.size() * sizeof(int32_t);
    uintmax_t bytes = 8 + 4 + identity_.size() + 7 * 4 + token_bytes + kDigestSize;
    if (bytes > budget_) return false;
    for (const auto& blob : ck.blobs) {
        if (blob.name.empty() || blob.name.size() > kMaxName) return false;
        const auto overhead = 12 + blob.name.size();
        if (overhead > budget_ - bytes || blob.bytes.size() > budget_ - bytes - overhead) return false;
        bytes += overhead + blob.bytes.size();
    }
    Sha256 hash;
    Digest digest;
    if (!hash.add(identity_.data(), identity_.size()) ||
        !hash.add(ck.tokens.data(), token_bytes) || !hash.finish(digest)) return false;
    const auto name = hex_digest(digest) + ".uckp";
    auto tmp = (dir_ / ".uka-prefix-tmp-XXXXXX").string();
    const int fd = mkstemp(tmp.data());
    if (fd < 0) return false;
    FILE* file = fdopen(fd, "wb");
    bool ok = false;
    if (file) {
        Writer out{file, {}};
        ok = write_payload(out, ck, identity_, allow_hint) && std::fflush(file) == 0 &&
             fsync(fd) == 0;
        ok = std::fclose(file) == 0 && ok;
    } else {
        ::close(fd);
    }
    if (ok) {
        prune(bytes, name);
        uintmax_t remaining = budget_ - bytes;
        for (const auto& [key, entry] : entries_) {
            if (key == name) continue;
            if (entry.bytes > remaining) {
                ok = false;
                break;
            }
            remaining -= entry.bytes;
        }
        if (ok) ok = ::rename(tmp.c_str(), (dir_ / name).c_str()) == 0;
    }
    if (!ok) {
        ::unlink(tmp.c_str());
        return false;
    }
    entries_[name] = {ck.tokens, allow_hint && ck.next_token_hint >= 0, bytes,
                      fs::file_time_type::clock::now()};
    const int dir_fd = ::open(dir_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) return false;
    ok = fsync(dir_fd) == 0;
    ::close(dir_fd);
    return ok;
}

std::optional<SequenceCheckpoint> CheckpointDisk::best_prefix(
    const std::vector<int32_t>& prompt, size_t min_hit, int alignment, bool allow_exact) {
    while (true) {
        auto best = entries_.end();
        size_t hit = min_hit;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            const auto& entry = it->second;
            const size_t n = entry.tokens.size();
            if (n <= hit || n > prompt.size() ||
                (n == prompt.size() ? !(allow_exact && entry.has_hint)
                                    : (alignment > 0 && n % alignment != 0)) ||
                !std::equal(entry.tokens.begin(), entry.tokens.end(), prompt.begin())) continue;
            best = it;
            hit = n;
        }
        if (best == entries_.end()) return std::nullopt;
        auto file = open_checkpoint(dir_ / best->first);
        struct stat st{};
        SequenceCheckpoint ck;
        if (file && fstat(fileno(file.get()), &st) == 0 && S_ISREG(st.st_mode) &&
            st.st_size >= 0 && uintmax_t(st.st_size) == best->second.bytes) {
            Reader in{file.get(), best->second.bytes - kDigestSize, {}};
            if (read_prefix(in, identity_, max_tokens_, ck) && ck.tokens == best->second.tokens &&
                (hit < prompt.size() || ck.next_token_hint >= 0) && read_payload(in, ck)) {
                ck.key = "disk:" + best->first;
                ck.cache_identity = identity_;
                return ck;
            }
        }
        std::fprintf(stderr, "[uka] Rejected disk checkpoint %s\n", best->first.c_str());
        best->second.tokens.clear();
    }
}

} // namespace uka
