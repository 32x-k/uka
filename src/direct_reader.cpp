#include "uka/direct_reader.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace uka {

bool DirectReader::read_buffered(int fd, void* dst, uint64_t off, size_t n) {
    if (off > INT64_MAX || n > INT64_MAX - off) return false;
    auto* p = static_cast<uint8_t*>(dst);
    while (n) {
        const size_t chunk = std::min(n, size_t(4) << 20);
        ssize_t r = ::pread(fd, p, chunk, static_cast<off_t>(off));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r;
        off += uint64_t(r);
        n -= size_t(r);
    }
    return true;
}

// A full mincore walk of multi-GiB files can block the foreground's
// mappings. Sampling only selects optional read-ahead, never source bytes.
bool cold_checkpoint_file(const std::string& path) {
    std::unique_ptr<FILE, int (*)(FILE*)> file(std::fopen(path.c_str(), "rbe"), &std::fclose);
    const long page = sysconf(_SC_PAGESIZE);
    struct stat info{};
    if (!file || page <= 0 || fstat(fileno(file.get()), &info) || info.st_size <= 0) return false;
    const size_t size = info.st_size;
    auto* map = static_cast<char*>(mmap(nullptr, size, PROT_NONE, MAP_PRIVATE, fileno(file.get()), 0));
    if (map == MAP_FAILED) return false;
    constexpr size_t samples = 9;
    unsigned char vec[32];
    const size_t pages = (size - 1) / page + 1;
    const size_t width = std::min(pages, sizeof(vec));
    const size_t n = std::min(samples, pages / width);
    size_t resident = 0;
    bool ok = true;
    for (size_t i = 0; i < n; ++i) {
        const size_t first = (pages * (2 * i + 1) / n - width) / 2;
        if (mincore(map + first * page, width * page, vec)) {
            ok = false;
            break;
        }
        for (size_t j = 0; j < width; ++j) resident += vec[j] & 1;
    }
    munmap(map, size);
    return ok && resident * 10 < n * width * 7;
}

// Warm the page cache in parallel with foreground validation and packing.
// Only the original mapping supplies weight bytes to the loader.
void prefetch_range(std::stop_token stop, const std::string& path, size_t first, size_t end) {
    if (first >= end || stop.stop_requested()) return;
    constexpr size_t chunk = 4u << 20;
    std::unique_ptr<FILE, int (*)(FILE*)> file(
        std::fopen(path.c_str(), "rbe"), &std::fclose);
    if (!file) return;
    const int fd = fileno(file.get());
    std::atomic<size_t> next{first};
    std::jthread readers[6];
    for (auto& worker : readers) {
        worker = std::jthread([&, fd] {
            std::unique_ptr<uint8_t[]> scratch(new (std::nothrow) uint8_t[chunk]);
            while (scratch && !stop.stop_requested()) {
                const size_t off = next.fetch_add(chunk, std::memory_order_relaxed);
                if (off >= end || !DirectReader::read_buffered(
                        fd, scratch.get(), off, std::min(chunk, end - off))) break;
            }
        });
    }
}

void prefetch_checkpoint_file(std::stop_token stop, const std::string& path) noexcept {
    try {
        if (!stop.stop_requested() && std::filesystem::is_regular_file(path) && !std::filesystem::exists(path + ".aria2") &&
            cold_checkpoint_file(path)) {
            prefetch_range(stop, path, 0, std::filesystem::file_size(path));
        }
    } catch (const std::exception&) {
        // Read-ahead is optional. The foreground reader checks the file.
    }
}

namespace {

constexpr size_t kBounce = 8u << 20;   // bounce buffer for misaligned destinations
constexpr size_t kReqMax = 16u << 20;  // max bytes per direct read request

// Sequential O_DIRECT reads of an aligned range into an aligned buffer.
bool direct_seq(int fd, void* dst, uint64_t off, size_t n) {
    auto* p = static_cast<uint8_t*>(dst);
    while (n) {
        const size_t req = std::min(n, kReqMax);
        ssize_t r = ::pread(fd, p, req, static_cast<off_t>(off));
        if (r <= 0) return false;
        p += r;
        off += uint64_t(r);
        n -= size_t(r);
    }
    return true;
}

} // namespace

DirectReader::~DirectReader() {
    if (fd_ >= 0) ::close(fd_);
    if (dfd_ >= 0) ::close(dfd_);
}

bool DirectReader::open(const std::string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) return false;
    int d = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (d >= 0) {
        // Probe the required alignment: try 4096 then 512.
        for (size_t a : {size_t(4096), size_t(512)}) {
            void* buf = nullptr;
            if (posix_memalign(&buf, a, a) == 0) {
                ssize_t r = ::pread(d, buf, a, 0);
                free(buf);
                if (r == ssize_t(a)) { align_ = a; break; }
            }
        }
        if (align_) dfd_ = d;
        else ::close(d);
    }
    return true;
}

bool DirectReader::read_into(void* dst, uint64_t off, size_t n) const {
    if (fd_ < 0 || n == 0) return n == 0;
    if (off > INT64_MAX || n > INT64_MAX - off) return false;
    if (!align_ || n < (64u << 10)) return read_buffered(fd_, dst, off, n);

    const uint64_t mid_beg = (off + align_ - 1) & ~(align_ - 1);
    const uint64_t mid_end = (off + n) & ~(align_ - 1);
    if (mid_beg >= mid_end) return read_buffered(fd_, dst, off, n);

    auto* d = static_cast<uint8_t*>(dst);
    if (mid_beg > off && !read_buffered(fd_, d, off, size_t(mid_beg - off))) return false;
    if (off + n > mid_end &&
        !read_buffered(fd_, d + (mid_end - off), mid_end, size_t(off + n - mid_end))) return false;

    void* mid_dst = d + (mid_beg - off);
    const size_t mid_len = size_t(mid_end - mid_beg);
    if ((reinterpret_cast<uintptr_t>(mid_dst) & (align_ - 1)) == 0)
        return direct_seq(dfd_, mid_dst, mid_beg, mid_len);

    // Misaligned destination: direct-read aligned chunks into a bounce buffer.
    void* bounce = nullptr;
    if (posix_memalign(&bounce, align_, kBounce) != 0)
        return read_buffered(fd_, mid_dst, mid_beg, mid_len);
    bool ok = true;
    for (size_t done = 0; ok && done < mid_len;) {
        const size_t req = std::min(mid_len - done, kBounce);
        ok = direct_seq(dfd_, bounce, mid_beg + done, req);
        if (ok) std::memcpy(static_cast<uint8_t*>(mid_dst) + done, bounce, req);
        done += req;
    }
    free(bounce);
    return ok;
}

bool DirectReader::read_into_mt(void* dst, uint64_t off, size_t n, int threads) const {
    if (threads < 2 || n < (64u << 20)) return read_into(dst, off, n);
    if (!align_) return read_into(dst, off, n);
    if (off > INT64_MAX || n > INT64_MAX - off) return false;
    // Split at alignment boundaries so each worker keeps the dst/off relation.
    const uint64_t a = align_;
    const uint64_t beg = (off + a - 1) & ~(a - 1);
    const uint64_t end = (off + n) & ~(a - 1);
    if (beg >= end) return read_into(dst, off, n);
    const size_t mid = size_t(end - beg);
    const int nt = std::min(threads, int(mid / (16u << 20)) + 1);
    std::vector<std::thread> ws;
    ws.reserve(nt + 2);
    // Separate byte-sized objects let each reader publish its own result.
    // Packed bits would race when workers complete on the same word.
    std::vector<uint8_t> ok(size_t(nt) + 2, true);
    auto* d = static_cast<uint8_t*>(dst);
    if (beg > off)
        ws.emplace_back([&, this] { ok[nt] = read_buffered(fd_, d, off, size_t(beg - off)); });
    if (off + n > end)
        ws.emplace_back([&, this] {
            ok[nt + 1] = read_buffered(fd_, d + (end - off), end, size_t(off + n - end));
        });
    for (int t = 0; t < nt; ++t) {
        const size_t c0 = (mid * size_t(t) / nt + a - 1) & ~(a - 1);
        const size_t c1 = (mid * size_t(t + 1) / nt + a - 1) & ~(a - 1);
        if (c1 <= c0) continue;
        ws.emplace_back([&, this, t, c0, c1] {
            ok[t] = read_into(d + (beg + c0 - off), beg + c0, c1 - c0);
        });
    }
    for (auto& w : ws) w.join();
    for (bool b : ok) if (!b) return false;
    return true;
}

double file_resident_fraction(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1.0;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return -1.0; }
    const size_t size = size_t(st.st_size);
    void* p = ::mmap(nullptr, size, PROT_NONE, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return -1.0;
    const size_t pages = (size + 4095) / 4096;
    std::vector<unsigned char> vec(pages);
    if (::mincore(p, size, vec.data()) != 0) { ::munmap(p, size); return -1.0; }
    size_t res = 0;
    for (size_t i = 0; i < pages; ++i) res += vec[i] & 1;
    ::munmap(p, size);
    return double(res) / double(pages);
}

void file_evict(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
}

} // namespace uka
