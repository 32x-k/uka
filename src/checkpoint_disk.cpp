#include "uka/checkpoint_disk.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <openssl/evp.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace uka {
namespace fs = std::filesystem;
namespace {

constexpr uint64_t kMagic = 0x3154504b43414b55ULL;
constexpr uint32_t kVersion = 1;
constexpr uint32_t kPagedVersion = 2;
constexpr size_t kDigestSize = 32;
constexpr uint32_t kMaxName = 4096;
constexpr uint32_t kMaxBlobs = 4096;
static_assert(std::endian::native == std::endian::little);

using Digest = std::array<unsigned char, kDigestSize>;
struct FileClose {
    void operator()(FILE* file) const { if (file) std::fclose(file); }
};
using File = std::unique_ptr<FILE, FileClose>;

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
    if (fd < 0) return File();
    FILE* file = fdopen(fd, "rb");
    if (!file) ::close(fd);
    return File(file);
}

struct Reader {
    FILE* file;
    uintmax_t left;
    Sha256 hash;
    bool paged = false;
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

// V2 puts the ordered page directory before the identity so eviction can
// account for every model without reading tensor data. V1 remains inline.
struct PageRef {
    Digest digest;
    uint32_t size;
    std::string name() const { return hex_digest(digest) + ".upage"; }
};
using Directory = std::vector<PageRef>;

bool read_directory(Reader& in, Directory& refs, uintmax_t budget) {
    uint64_t magic;
    uint32_t version, count;
    if (!in.field(magic) || magic != kMagic || !in.field(version)) return false;
    if (version == kVersion) return true;
    in.paged = true;
    if (version != kPagedVersion || !in.field(count) ||
        count > in.left / (kDigestSize + 4)) return false;
    for (uint32_t i = 0; i < count; ++i) {
        PageRef ref;
        if (!in.field(ref.digest) || !in.field(ref.size) || !ref.size ||
            ref.size > CheckpointBlob::page_bytes || ref.size > budget) return false;
        budget -= ref.size;
        refs.push_back(ref);
    }
    return true;
}

bool read_prefix(Reader& in, const std::string& identity, size_t max_tokens,
                 SequenceCheckpoint& ck) {
    uint32_t count, flags;
    std::array<char, 2 * kDigestSize> id;
    if (!in.bytes(id.data(), id.size()) || std::string_view(id.data(), id.size()) != identity ||
        !in.field(count) || count == 0 || count > max_tokens ||
        !in.field(flags) || flags > 15 ||
        !in.field(ck.ple_prev[0]) || !in.field(ck.ple_prev[1]) ||
        !in.field(ck.next_token_hint) || ck.next_token_hint < -1 ||
        !in.field(ck.dflash_ctx_next) || ck.dflash_ctx_next < -1 ||
        count > in.left / sizeof(int32_t)) return false;
    ck.cur_pos = static_cast<int>(count);
    ck.decode_index_valid = flags & 1;
    ck.kv_int8 = flags & 2;
    ck.fixed_prefix_boundary = flags & 4;
    ck.decode_produced = flags & 8;
    ck.tokens.resize(count);
    return in.bytes(ck.tokens.data(), ck.tokens.size() * sizeof(int32_t));
}

template<class Load>
bool read_payload(Reader& in, SequenceCheckpoint& ck, const Directory& refs, Load load) {
    size_t next = 0;
    uint32_t count;
    if (!in.field(count) || count == 0 || count > kMaxBlobs) return false;
    ck.blobs.resize(count);
    for (auto& blob : ck.blobs) {
        uint32_t name_size;
        uint64_t data_size;
        if (!in.field(name_size) || name_size == 0 || name_size > kMaxName ||
            !in.field(data_size) || name_size > in.left) return false;
        blob.name.resize(name_size);
        if (!in.bytes(blob.name.data(), name_size)) return false;
        if (in.paged) {
            uint32_t heads;
            if (!in.field(heads)) return false;
            if (heads) {
                if (data_size % heads) return false;
                blob.heads = heads;
                blob.head_bytes = data_size / heads;
                const size_t n = heads * blob.per_head();
                if (n > refs.size() - next) return false;
                for (size_t i = 0; i < n; ++i) {
                    auto page = load(refs[next++]);
                    if (!page) return false;
                    blob.pages.push_back(std::move(page));
                }
                if (!blob.valid()) return false;
                continue;
            }
        }
        if (data_size > in.left) return false;
        blob.bytes.resize(data_size);
        if (!in.bytes(blob.bytes.data(), data_size)) return false;
    }
    if (next != refs.size()) return false;
    Digest expected, actual;
    return in.left == 0 && in.hash.finish(actual) &&
           std::fread(expected.data(), 1, expected.size(), in.file) == expected.size() &&
           actual == expected && std::fgetc(in.file) == EOF && !std::ferror(in.file);
}

bool write_payload(Writer& out, const SequenceCheckpoint& ck, const std::string& identity,
                   bool allow_hint, bool paged, const Directory& refs) {
    const uint32_t flags = (ck.decode_index_valid ? 1 : 0) | (ck.kv_int8 ? 2 : 0) |
        (ck.fixed_prefix_boundary ? 4 : 0) | (ck.decode_produced ? 8 : 0);
    if (!out.field(kMagic) || !out.field(paged ? kPagedVersion : kVersion)) return false;
    if (paged) {
        if (!out.field(uint32_t(refs.size()))) return false;
        for (const auto& ref : refs)
            if (!out.field(ref.digest) || !out.field(ref.size)) return false;
    }
    if (!out.bytes(identity.data(), identity.size()) ||
        !out.field(uint32_t(ck.tokens.size())) || !out.field(flags) ||
        !out.field(ck.ple_prev[0]) || !out.field(ck.ple_prev[1]) ||
        !out.field(allow_hint ? ck.next_token_hint : -1) || !out.field(int32_t(ck.dflash_ctx_next)) ||
        !out.bytes(ck.tokens.data(), ck.tokens.size() * sizeof(int32_t)) ||
        !out.field(uint32_t(ck.blobs.size()))) return false;
    for (const auto& blob : ck.blobs) {
        if (!out.field(uint32_t(blob.name.size())) || !out.field(uint64_t(blob.size())) ||
            !out.bytes(blob.name.data(), blob.name.size()) ||
            (paged && !out.field(uint32_t(blob.heads))) ||
            !out.bytes(blob.bytes.data(), blob.bytes.size())) return false;
    }
    Digest digest;
    return out.hash.finish(digest) &&
           std::fwrite(digest.data(), 1, digest.size(), out.file) == digest.size();
}

constexpr std::string_view kIdentityCacheMagic = "uka-checkpoint-identity-cache-v1";
constexpr uintmax_t kMaxIdentityCacheEntryBytes = 1u << 20;

struct Fd {
    int fd = -1;
    explicit Fd(int value = -1) : fd(value) {}
    ~Fd() { if (fd >= 0) ::close(fd); }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    int release() {
        const int result = fd;
        fd = -1;
        return result;
    }
};

std::string hex_encode(const void* data, size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    std::string result;
    result.reserve(size * 2);
    constexpr char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < size; ++i) {
        result += hex[bytes[i] >> 4];
        result += hex[bytes[i] & 15];
    }
    return result;
}

int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

bool decode_digest(std::string_view text, Digest& digest) {
    if (text.size() != digest.size() * 2) return false;
    for (size_t i = 0; i < digest.size(); ++i) {
        const int high = hex_value(text[i * 2]);
        const int low = hex_value(text[i * 2 + 1]);
        if (high < 0 || low < 0) return false;
        digest[i] = static_cast<unsigned char>((high << 4) | low);
    }
    return true;
}

struct FileIdentityKey {
    fs::path real_path;
    std::string key;
    uint64_t size = 0;
    int64_t mtime_sec = 0;
    int64_t mtime_nsec = 0;
};

bool make_file_identity_key(const std::string& path, FileIdentityKey& out) {
    std::error_code ec;
    const fs::path real = fs::canonical(path, ec);
    if (ec || real.empty()) return false;
    struct stat st {};
    if (::stat(real.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    const std::string real_string = real.string();
    out.real_path = real;
    out.size = static_cast<uint64_t>(st.st_size);
    out.mtime_sec = static_cast<int64_t>(st.st_mtim.tv_sec);
    out.mtime_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
    out.key = "uka-file-key-v1\nrealpath_len=" + std::to_string(real_string.size()) + "\n";
    out.key.append(real_string);
    out.key += "\nsize=" + std::to_string(out.size);
    out.key += "\nmtime_sec=" + std::to_string(out.mtime_sec);
    out.key += "\nmtime_nsec=" + std::to_string(out.mtime_nsec);
    out.key += "\ndev=" + std::to_string(static_cast<unsigned long long>(st.st_dev));
    out.key += "\nino=" + std::to_string(static_cast<unsigned long long>(st.st_ino));
    out.key += "\n";
    return true;
}

std::string identity_cache_name(const std::string& key) {
    Sha256 hash;
    Digest digest;
    if (!hash.add(key.data(), key.size()) || !hash.finish(digest)) return {};
    return hex_digest(digest) + ".uic";
}

bool read_identity_cache_entry(const fs::path& path, const std::string& key, Digest& digest) {
    Fd file(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    if (file.fd < 0) return false;
    struct stat st {};
    if (::fstat(file.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        static_cast<uintmax_t>(st.st_size) > kMaxIdentityCacheEntryBytes) return false;
    std::string content(static_cast<size_t>(st.st_size), '\0');
    size_t done = 0;
    while (done < content.size()) {
        const ssize_t n = ::read(file.fd, content.data() + done, content.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    size_t pos = kIdentityCacheMagic.size();
    if (content.size() <= pos || content.compare(0, pos, kIdentityCacheMagic) != 0 ||
        content[pos++] != '\n') return false;
    const size_t key_end = content.find('\n', pos);
    if (key_end == std::string::npos) return false;
    const std::string key_hex = hex_encode(key.data(), key.size());
    if (content.compare(pos, key_end - pos, key_hex) != 0) return false;
    pos = key_end + 1;
    const size_t digest_end = content.find('\n', pos);
    if (digest_end == std::string::npos || digest_end + 1 != content.size()) return false;
    return decode_digest(std::string_view(content).substr(pos, digest_end - pos), digest);
}

bool write_all(int fd, const char* data, size_t size) {
    while (size) {
        const ssize_t n = ::write(fd, data, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        data += n;
        size -= static_cast<size_t>(n);
    }
    return true;
}

bool write_identity_cache_entry(const fs::path& dir, const std::string& name,
                                const std::string& key, const Digest& digest) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return false;
    const fs::path final_path = dir / name;
    static std::atomic<unsigned> counter = 0;
    const std::string tmp_name = name + ".tmp." + std::to_string(::getpid()) + "." +
        std::to_string(counter.fetch_add(1, std::memory_order_relaxed));
    const fs::path tmp_path = dir / tmp_name;
    Fd file(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
    if (file.fd < 0) return false;
    const std::string content = std::string(kIdentityCacheMagic) + "\n" +
        hex_encode(key.data(), key.size()) + "\n" + hex_encode(digest.data(), digest.size()) + "\n";
    bool ok = write_all(file.fd, content.data(), content.size()) && ::fsync(file.fd) == 0;
    const int raw = file.release();
    if (::close(raw) != 0) ok = false;
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

bool hash_file_contents(const FileIdentityKey& file_key, Digest& digest,
                        uint64_t& bytes_hashed, bool progress) {
    Fd file(::open(file_key.real_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    if (file.fd < 0) return false;
#ifdef POSIX_FADV_NOREUSE
    (void)::posix_fadvise(file.fd, 0, 0, POSIX_FADV_NOREUSE);
#endif
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    const std::string display_path = file_key.real_path.string();
    const auto start = std::chrono::steady_clock::now();
    if (progress) {
        std::fprintf(stderr, "[uka] checkpoint identity: hashing %s (%.2f GiB)\n",
                     display_path.c_str(), file_key.size / gib);
    }
    Sha256 hash;
    std::vector<char> buffer(1u << 20);
    uint64_t done = 0;
    uint64_t next_report = 1ull << 30;
    off_t offset = 0;
    while (true) {
        const ssize_t n = ::read(file.fd, buffer.data(), buffer.size());
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) return false;
        if (n == 0) break;
        if (!hash.add(buffer.data(), static_cast<size_t>(n))) return false;
        (void)::posix_fadvise(file.fd, offset, n, POSIX_FADV_DONTNEED);
        offset += n;
        done += static_cast<uint64_t>(n);
        if (progress && done >= next_report && done < file_key.size) {
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            const double speed = elapsed > 0.0 ? done / gib / elapsed : 0.0;
            std::fprintf(stderr, "[uka] checkpoint identity: %s %.2f/%.2f GiB (%.2f GiB/s)\n",
                         display_path.c_str(), done / gib, file_key.size / gib, speed);
            next_report = done + (1ull << 30);
        }
    }
    struct stat st {};
    if (::fstat(file.fd, &st) != 0 || static_cast<uint64_t>(st.st_size) != file_key.size ||
        static_cast<int64_t>(st.st_mtim.tv_sec) != file_key.mtime_sec ||
        static_cast<int64_t>(st.st_mtim.tv_nsec) != file_key.mtime_nsec) return false;
    if (!hash.finish(digest)) return false;
    bytes_hashed = done;
    if (progress) {
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const double speed = elapsed > 0.0 ? done / gib / elapsed : 0.0;
        std::fprintf(stderr, "[uka] checkpoint identity: %s %.2f/%.2f GiB in %.1f s (%.2f GiB/s)\n",
                     display_path.c_str(), done / gib, file_key.size / gib, elapsed, speed);
    }
    return true;
}

} // namespace

std::filesystem::path default_checkpoint_identity_cache_dir() {
    if (const char* value = std::getenv("UKA_CKPT_IDENTITY_CACHE_DIR"); value && *value)
        return fs::path(value);
    if (const char* value = std::getenv("XDG_CACHE_HOME"); value && *value)
        return fs::path(value) / "uka" / "checkpoint-identity";
    if (const char* value = std::getenv("HOME"); value && *value)
        return fs::path(value) / ".cache" / "uka" / "checkpoint-identity";
    if (const char* value = std::getenv("UKA_PREFIX_DISK_DIR"); value && *value)
        return fs::path(value) / ".checkpoint-identity";
    return {};
}

std::string checkpoint_identity(const std::vector<std::string>& files, const std::string& config) {
    CheckpointIdentityOptions options;
    return checkpoint_identity(files, config, options, nullptr);
}

std::string checkpoint_identity(const std::vector<std::string>& files, const std::string& config,
                                const CheckpointIdentityOptions& options,
                                CheckpointIdentityStats* stats) {
    if (stats) *stats = CheckpointIdentityStats{};
    struct Shard {
        FileIdentityKey file;
        Digest digest{};
        std::string cache;
        uint64_t bytes = 0;
        bool hit = false;
    };
    std::vector<Shard> shards(files.size());
    std::vector<size_t> missing;
    std::set<std::string> scheduled;
    std::vector<size_t> aliases;
    size_t large = 0;
    auto cached = [&](Shard& s) {
        return !s.cache.empty() &&
               read_identity_cache_entry(options.cache_dir / s.cache, s.file.key, s.digest);
    };
    for (size_t i = 0; i < files.size(); ++i) {
        auto& s = shards[i];
        if (!make_file_identity_key(files[i], s.file)) return {};
        if (options.use_cache && !options.cache_dir.empty()) {
            s.cache = identity_cache_name(s.file.key);
            if (s.cache.empty()) return {};
            if (cached(s)) {
                s.hit = true;
                continue;
            }
            // Encountering the same path twice must not race a cache write.
            if (!scheduled.insert(s.file.key).second) {
                aliases.push_back(i);
                continue;
            }
        }
        missing.push_back(i);
        large += s.file.size >= (1u << 20);
    }

    auto hash_one = [&](Shard& s) {
        if (!hash_file_contents(s.file, s.digest, s.bytes, options.progress)) return false;
        if (!s.cache.empty())
            (void)write_identity_cache_entry(options.cache_dir, s.cache, s.file.key, s.digest);
        return true;
    };
    if (large > 1) {
        // A GGUF shard and each separate weight file have independent
        // digests. Start the largest first, but combine in input order.
        std::stable_sort(missing.begin(), missing.end(), [&](size_t a, size_t b) {
            return shards[a].file.size > shards[b].file.size;
        });
        std::atomic_size_t cursor{0};
        std::atomic_bool failed{false};
        auto run = [&] {
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t i = cursor.fetch_add(1, std::memory_order_relaxed);
                if (i >= missing.size()) break;
                if (!hash_one(shards[missing[i]])) failed.store(true, std::memory_order_relaxed);
            }
        };
        {
            std::vector<std::jthread> workers;
            for (size_t i = 1; i < std::min<size_t>(large, 4); ++i)
                workers.emplace_back(run);
            run();
        }
        if (failed.load()) return {};
        for (size_t i = 0; i < files.size(); ++i) {
            FileIdentityKey check;
            if (!make_file_identity_key(files[i], check) || check.key != shards[i].file.key)
                return {};
        }
    } else {
        for (size_t i : missing)
            if (!hash_one(shards[i])) return {};
    }
    for (size_t i : aliases) {
        auto& s = shards[i];
        s.hit = cached(s);
        if (!s.hit && !hash_one(s)) return {};
    }

    Sha256 identity;
    for (const auto& s : shards) {
        if (stats) {
            ++stats->files;
            stats->cache_hits += s.hit;
            stats->cache_misses += !s.hit;
            stats->bytes_hashed += s.bytes;
        }
        if (!identity.add(s.digest.data(), s.digest.size())) return {};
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
        if (name.size() == 70 && name.ends_with(".upage") &&
            name.find_first_not_of("0123456789abcdef") == 64 && fs::is_regular_file(it->symlink_status(ec))) {
            pages_[name].bytes = it->file_size(ec);
            continue;
        }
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
            Directory refs;
            const bool parsed = read_directory(in, refs, budget_);
            if (parsed) {
                for (const auto& ref : refs) entry.pages.push_back(ref.name());
            }
            if (parsed && read_prefix(in, identity_, max_tokens_, ck)) {
                entry.tokens = std::move(ck.tokens);
                entry.has_hint = ck.next_token_hint >= 0;
                entry.fixed_prefix_boundary = ck.fixed_prefix_boundary;
                entry.decode_produced = ck.decode_produced;
            }
        }
        entries_.emplace(name, std::move(entry));
    }
    if (ec) {
        close();
        return false;
    }
    prune(nullptr, {});
    if (!collect_pages()) {
        close();
        return false;
    }
    return true;
}

void CheckpointDisk::close() {
    pages_.clear();
    entries_.clear();
    if (lock_ >= 0) ::close(lock_);
    lock_ = -1;
}

bool CheckpointDisk::clear() {
    if (lock_ < 0) {
        entries_.clear();
        return true;
    }
    bool ok = true;
    for (auto it = entries_.begin(); it != entries_.end();) {
        std::error_code remove_ec;
        fs::remove(dir_ / it->first, remove_ec);
        if (remove_ec) {
            std::fprintf(stderr, "[uka] Disk checkpoint clear failed for %s: %s\n",
                         (dir_ / it->first).c_str(), remove_ec.message().c_str());
            ok = false;
            ++it;
        } else {
            it = entries_.erase(it);
        }
    }

    if (!collect_pages()) ok = false;
    std::error_code scan_ec;
    for (fs::directory_iterator it(dir_, scan_ec), end; !scan_ec && it != end; it.increment(scan_ec)) {
        const auto name = it->path().filename().string();
        if (!name.starts_with(".uka-prefix-tmp-")) continue;
        std::error_code remove_ec;
        fs::remove(it->path(), remove_ec);
        if (remove_ec) {
            std::fprintf(stderr, "[uka] Disk checkpoint temporary-file clear failed for %s: %s\n",
                         it->path().c_str(), remove_ec.message().c_str());
            ok = false;
        }
    }
    if (scan_ec) {
        std::fprintf(stderr, "[uka] Disk checkpoint clear scan failed for %s: %s\n",
                     dir_.c_str(), scan_ec.message().c_str());
        ok = false;
    }

    const int dir_fd = ::open(dir_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) {
        ok = false;
    } else {
        if (fsync(dir_fd) != 0) {
            std::fprintf(stderr, "[uka] Disk checkpoint clear directory fsync failed: %s\n", std::strerror(errno));
            ok = false;
        }
        ::close(dir_fd);
    }
    return ok && entries_.empty();
}

uintmax_t CheckpointDisk::total_bytes() const {
    return projected(nullptr, {});
}

uintmax_t CheckpointDisk::projected(const Entry* incoming, const std::string& replacing) const {
    std::set<std::string_view> seen;
    uintmax_t total = 0;
    auto add = [&](const Entry& e) {
        total += e.bytes;
        for (const auto& name : e.pages) {
            auto it = pages_.find(name);
            if (it != pages_.end() && seen.insert(name).second) total += it->second.bytes;
        }
    };
    if (incoming) add(*incoming);
    for (const auto& [key, entry] : entries_) if (key != replacing) add(entry);
    return total;
}

bool CheckpointDisk::collect_pages() {
    std::set<std::string_view> used;
    for (const auto& [key, entry] : entries_)
        for (const auto& name : entry.pages) used.insert(name);
    bool ok = true;
    for (auto it = pages_.begin(); it != pages_.end();) {
        if (!used.contains(it->first)) {
            std::error_code ec;
            fs::remove(dir_ / it->first, ec);
            if (!ec) {
                it = pages_.erase(it);
                continue;
            }
            ok = false;
        }
        ++it;
    }
    return ok;
}

void CheckpointDisk::prune(const Entry* incoming, const std::string& replacing) {
    while (projected(incoming, replacing) > budget_) {
        auto oldest = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->first != replacing &&
                (oldest == entries_.end() || it->second.stamp < oldest->second.stamp)) oldest = it;
        }
        if (oldest == entries_.end()) break;
        std::error_code ec;
        fs::remove(dir_ / oldest->first, ec);
        if (ec) break;
        entries_.erase(oldest);
    }
}

bool CheckpointDisk::save(const SequenceCheckpoint& ck, bool allow_hint) {
    if (!ck.cache_identity.empty() && ck.cache_identity != identity_) return false;
    if (lock_ < 0 || ck.had_vision || !ck.continuation_safe || ck.cur_pos <= 0 ||
        ck.tokens.size() != size_t(ck.cur_pos) || ck.tokens.size() > max_tokens_ ||
        ck.blobs.empty() || ck.blobs.size() > kMaxBlobs) return false;
    const size_t token_bytes = ck.tokens.size() * sizeof(int32_t);
    uintmax_t bytes = 8 + 4 + identity_.size() + 7 * 4 + token_bytes + kDigestSize;
    if (bytes > budget_) return false;
    Directory refs;
    std::vector<CheckpointBlob::Page> data;
    // Reuse digests only for still-live immutable objects. The index does
    // not keep evicted RAM payloads alive between disk operations.
    std::unordered_map<const void*, std::string_view> known;
    for (const auto& [key, entry] : pages_) {
        if (auto page = entry.resident.lock()) known.emplace(page.get(), std::string_view(key).substr(0, 64));
    }
    bool paged = false;
    uintmax_t paged_bytes = 0;
    for (const auto& blob : ck.blobs) {
        if (!blob.valid() || blob.heads > UINT32_MAX || blob.size() > budget_ - paged_bytes) return false;
        if (blob.heads) {
            paged = true;
            paged_bytes += blob.size();
        }
        for (const auto& page : blob.pages) {
            PageRef ref{{}, uint32_t(page->size())};
            if (const auto it = known.find(page.get()); it != known.end()) {
                if (!decode_digest(it->second, ref.digest)) return false;
            } else {
                Sha256 sha;
                if (!sha.add(page->data(), page->size()) || !sha.finish(ref.digest)) return false;
            }
            refs.push_back(ref);
            data.push_back(page);
        }
        if (blob.name.empty() || blob.name.size() > kMaxName) return false;
        const auto overhead = 12 + blob.name.size();
        if (overhead > budget_ - bytes || blob.bytes.size() > budget_ - bytes - overhead) return false;
        bytes += overhead + blob.bytes.size();
    }
    if (paged) {
        if (refs.size() > UINT32_MAX) return false;
        bytes += 4 + refs.size() * (kDigestSize + 4) + ck.blobs.size() * 4;
        if (bytes > budget_ || paged_bytes > budget_ - bytes) return false;
    }
    Sha256 hash;
    Digest digest;
    if (!hash.add(identity_.data(), identity_.size()) ||
        !hash.add(ck.tokens.data(), token_bytes) || !hash.finish(digest)) return false;
    const auto name = hex_digest(digest) + ".uckp";
    auto tmp = (dir_ / ".uka-prefix-tmp-XXXXXX").string();
    Entry incoming{ck.tokens, allow_hint && ck.next_token_hint >= 0,
                   ck.fixed_prefix_boundary, ck.decode_produced, bytes, fs::file_time_type::clock::now()};
    // Publish immutable pages first. A crash before the manifest rename leaves
    // only unreferenced files, collected under the exclusive lock on reopen.
    for (size_t i = 0; i < refs.size(); ++i) {
        const auto page_name = refs[i].name();
        incoming.pages.push_back(page_name);
        auto& page = pages_[page_name];
        if (page.bytes != refs[i].size) {
            auto path = tmp;
            const int out = mkstemp(path.data());
            if (out < 0) { collect_pages(); return false; }
            bool written = write_all(out, reinterpret_cast<const char*>(data[i]->data()), data[i]->size()) &&
                           fsync(out) == 0;
            written = ::close(out) == 0 && written;
            if (!written || ::rename(path.c_str(), (dir_ / page_name).c_str())) {
                ::unlink(path.c_str());
                collect_pages();
                return false;
            }
            page.bytes = refs[i].size;
        }
        page.resident = data[i];
    }
    const int fd = mkstemp(tmp.data());
    if (fd < 0) { collect_pages(); return false; }
    FILE* file = fdopen(fd, "wb");
    bool ok = false;
    if (file) {
        Writer out{file, {}};
        ok = write_payload(out, ck, identity_, allow_hint, paged, refs) && std::fflush(file) == 0 &&
             fsync(fd) == 0;
        ok = std::fclose(file) == 0 && ok;
    } else {
        ::close(fd);
    }
    if (ok) {
        prune(&incoming, name);
        ok = projected(&incoming, name) <= budget_ &&
             ::rename(tmp.c_str(), (dir_ / name).c_str()) == 0;
    }
    if (!ok) {
        ::unlink(tmp.c_str());
        collect_pages();
        return false;
    }
    entries_[name] = std::move(incoming);
    if (!collect_pages()) return false;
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
                                    : (alignment > 0 && n % alignment != 0 &&
                                       !entry.fixed_prefix_boundary && !entry.decode_produced)) ||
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
            Directory refs;
            auto load = [&](const PageRef& ref) -> CheckpointBlob::Page {
                const auto name = ref.name();
                auto it = pages_.find(name);
                if (it == pages_.end() || it->second.bytes != ref.size) return {};
                if (auto cached = it->second.resident.lock()) return cached;
                auto page = open_checkpoint(dir_ / name);
                if (!page) {
                    it->second.bytes = 0; // repair on the next save
                    return {};
                }
                std::vector<uint8_t> data(ref.size);
                Sha256 sha;
                Digest digest;
                if (std::fread(data.data(), 1, data.size(), page.get()) != data.size() ||
                    std::fgetc(page.get()) != EOF || std::ferror(page.get()) ||
                    !sha.add(data.data(), data.size()) || !sha.finish(digest) || digest != ref.digest) {
                    it->second.bytes = 0;
                    return {};
                }
                auto result = std::make_shared<const std::vector<uint8_t>>(std::move(data));
                it->second.resident = result;
                return result;
            };
            if (read_directory(in, refs, budget_) && read_prefix(in, identity_, max_tokens_, ck) && ck.tokens == best->second.tokens &&
                (hit < prompt.size() || ck.next_token_hint >= 0) && read_payload(in, ck, refs, load)) {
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
