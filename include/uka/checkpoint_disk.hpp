#pragma once

#include "uka/checkpoint_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <optional>

namespace uka {

inline void append_mix_identity(std::vector<std::string>& files, std::string& config,
                                const std::string& mix, const std::string& ple) {
    if (mix.empty()) return;
    config += ple.empty() ? "/mix1:v2:local" : "/mix1:v2:ple";
    files.push_back(mix);
    if (!ple.empty()) files.push_back(ple);
}

struct CheckpointIdentityStats {
    uint64_t files = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t bytes_hashed = 0;
};

struct CheckpointIdentityOptions {
    bool use_cache = false;
    bool progress = false;
    std::filesystem::path cache_dir;
};

std::filesystem::path default_checkpoint_identity_cache_dir();

// The GGUF shards include the tokenizer metadata. Extra paths cover weights
// loaded outside GGUF, and config covers the active execution layout.
std::string checkpoint_identity(const std::vector<std::string>& files,
                                const std::string& config);
std::string checkpoint_identity(const std::vector<std::string>& files,
                                const std::string& config,
                                const CheckpointIdentityOptions& options,
                                CheckpointIdentityStats* stats = nullptr);

class CheckpointDisk {
public:
    CheckpointDisk() = default;
    ~CheckpointDisk();
    CheckpointDisk(const CheckpointDisk&) = delete;
    CheckpointDisk& operator=(const CheckpointDisk&) = delete;

    bool open(const std::filesystem::path& dir, size_t budget, std::string identity,
              size_t max_tokens);
    void close();
    bool clear();
    bool save(const SequenceCheckpoint& ck, bool allow_hint);
    std::optional<SequenceCheckpoint> best_prefix(const std::vector<int32_t>& prompt,
                                                   size_t min_hit, int alignment,
                                                   bool allow_exact);

    // Read-only occupancy and prefix-overlap introspection for cache telemetry.
    size_t entry_count() const { return entries_.size(); }
    uintmax_t budget_bytes() const { return budget_; }
    uintmax_t total_bytes() const;
    size_t longest_prefix_overlap(const std::vector<int32_t>& prompt) const {
        size_t best = 0;
        for (const auto& item : entries_) {
            const auto& tokens = item.second.tokens;
            const size_t limit = std::min(prompt.size(), tokens.size());
            size_t overlap = 0;
            while (overlap < limit && prompt[overlap] == tokens[overlap]) ++overlap;
            best = std::max(best, overlap);
        }
        return best;
    }

private:
    struct Entry {
        std::vector<int32_t> tokens;
        bool has_hint = false;
        bool fixed_prefix_boundary = false;
        bool decode_produced = false;
        uintmax_t bytes = 0;
        std::filesystem::file_time_type stamp;
        std::vector<std::string> pages{};
    };

    struct DiskPage {
        size_t bytes = 0;
        std::weak_ptr<const std::vector<uint8_t>> resident;
    };
    std::map<std::string, DiskPage> pages_;
    uintmax_t projected(const Entry* incoming, const std::string& replacing) const;
    void prune(const Entry* incoming, const std::string& replacing);
    bool collect_pages();
    std::filesystem::path dir_;
    std::string identity_;
    uintmax_t budget_ = 0;
    size_t max_tokens_ = 0;
    int lock_ = -1;
    std::map<std::string, Entry> entries_;
};

} // namespace uka
