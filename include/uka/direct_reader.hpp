#pragma once
#include <cstddef>
#include <cstdint>
#include <stop_token>
#include <string>

namespace uka {

// Best-effort page-cache warmup. These helpers never supply model bytes.
bool cold_checkpoint_file(const std::string& path);
void prefetch_range(std::stop_token stop, const std::string& path, size_t first, size_t end);
void prefetch_checkpoint_file(std::stop_token stop, const std::string& path) noexcept;

// O_DIRECT file reader for model loading on filesystems where buffered mmap
// faulting is slower than direct reads (ntfs3 on this box: buffered ~2.3 GB/s
// vs O_DIRECT ~4.7 GB/s). Falls back to buffered pread when O_DIRECT is
// rejected by the filesystem or fails a probe read.
//
// read_into(dst, off, n): the unaligned head/tail of the range is always
// fetched with buffered pread. The aligned middle goes straight into dst when
// (dst - off) satisfies the device alignment, else through a small bounce
// buffer. Safe for concurrent calls from multiple threads.
class DirectReader {
public:
    ~DirectReader();
    bool open(const std::string& path);
    bool direct_ok() const { return align_ != 0; }
    size_t align() const { return align_; }
    int fd() const { return fd_; }
    // Read a contiguous range from an already open buffered shard. The
    // file position is shared with other readers and is never changed.
    static bool read_buffered(int fd, void* dst, uint64_t off, size_t n);
    bool read_into(void* dst, uint64_t off, size_t n) const;
    // Same as read_into but splits the range across worker threads.
    bool read_into_mt(void* dst, uint64_t off, size_t n, int threads) const;

private:
    int fd_ = -1;   // buffered fd (head/tail + fallback)
    int dfd_ = -1;  // O_DIRECT fd (aligned middle), -1 when unsupported
    size_t align_ = 0; // 0 => O_DIRECT unavailable, use buffered only
};

// Fraction of the file's pages currently resident in page cache [0,1];
// -1 on error. Used for the "warm file stays on the mmap path" policy.
double file_resident_fraction(const std::string& path);

// Drop the file's clean pages from page cache (posix_fadvise DONTNEED).
void file_evict(const std::string& path);

} // namespace uka
