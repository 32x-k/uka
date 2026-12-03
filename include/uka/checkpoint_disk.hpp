#pragma once

#include "uka/checkpoint_cache.hpp"

#include <filesystem>
#include <optional>

namespace uka {

// The GGUF shards include the tokenizer metadata. Extra paths cover weights
// loaded outside GGUF, and config covers the active execution layout.
std::string checkpoint_identity(const std::vector<std::string>& files,
                                const std::string& config);

class CheckpointDisk {
public:
    CheckpointDisk() = default;
    ~CheckpointDisk();
    CheckpointDisk(const CheckpointDisk&) = delete;
    CheckpointDisk& operator=(const CheckpointDisk&) = delete;

    bool open(const std::filesystem::path& dir, size_t budget, std::string identity,
              size_t max_tokens);
    void close();
    bool save(const SequenceCheckpoint& ck, bool allow_hint);
    std::optional<SequenceCheckpoint> best_prefix(const std::vector<int32_t>& prompt,
                                                   size_t min_hit, int alignment,
                                                   bool allow_exact);

private:
    struct Entry {
        std::vector<int32_t> tokens;
        bool has_hint = false;
        uintmax_t bytes = 0;
        std::filesystem::file_time_type stamp;
    };

    void prune(uintmax_t reserve, const std::string& replacing);
    std::filesystem::path dir_;
    std::string identity_;
    uintmax_t budget_ = 0;
    size_t max_tokens_ = 0;
    int lock_ = -1;
    std::map<std::string, Entry> entries_;
};

} // namespace uka
