#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>

namespace uka {

enum class PleBackend { resident_RAM, mmap, buffered_pread, async_io_uring };

struct PleNg8Options {
    PleBackend backend = PleBackend::async_io_uring;
    size_t cache_bytes = 64 * 1024 * 1024;
    static bool from_env(PleNg8Options& options, std::string& error);
};

class PleNg8 {
public:
    static constexpr size_t heads = 16;
    static constexpr size_t dim = 160;
    static constexpr size_t width = heads * dim;
    static constexpr size_t cache_bytes_per_row = 320;
    using Context = std::array<int32_t, 3>; // newest first, EOS-padded
    using Rows = std::array<uint64_t, heads>;

    struct Stats {
        uint64_t rows_read = 0;
        uint64_t cache_hits = 0;
        uint64_t evictions = 0;
        size_t cached_rows = 0;
    };

    PleNg8();
    ~PleNg8();
    bool open(const std::filesystem::path& directory, PleNg8Options options, std::string& error);
    const char* backend_name() const;
    Stats stats() const;
    Rows row_ids(Context context) const;
    // The caller owns width floats per context. Fetches deduplicate within the
    // batch, including with the cache disabled, and stage a bounded number of reads.
    bool lookup(std::span<const Context> contexts, float* output, std::string& error);
    static bool is_shard(const std::filesystem::path& path);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Prefix identity also hashes the complete backing safetensors files.
std::string ple_checkpoint_tag(const PleNg8* ng8, bool gguf_q8);

} // namespace uka
