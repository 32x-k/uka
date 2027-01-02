#pragma once

#include "uka/glimmer_graph.hpp"

#include <filesystem>
#include <string>

// Canonical SafeTensors loader for the Muse Glimmer 1.5 30B packed INT4 release.
//
// The loader reads `config.json` (text_config) and the fractional_q4 language
// tensors of the packed checkpoint, and skips shards that only contain
// `model.vision_*` tensors. It never downloads anything and never touches a
// vision tensor payload.
namespace uka::glimmer {

// Reads `<dir>/config.json` and fills `config`. Missing optional fields keep the
// canonical 30B defaults; contradictory layer_types / shape metadata is
// rejected instead of guessed.
bool load_glimmer_config(const std::filesystem::path& dir, GlimmerConfig& config,
                         std::string& error);

struct GlimmerLoadStats {
    int64_t shards_read = 0;
    int64_t vision_shards_skipped = 0;
    int64_t matrices = 0;
    int64_t norms = 0;
    uint64_t payload_bytes = 0;
};

// Loads the canonical language tensors into `weights` (owned storage, spans stay
// stable). `config` must already describe the checkpoint.
bool load_glimmer_weights(const std::filesystem::path& dir, const GlimmerConfig& config,
                          GlimmerWeights& weights, std::string& error,
                          GlimmerLoadStats* stats = nullptr,
                          const std::filesystem::path& pclq_cache = {},
                          const std::filesystem::path& bf16_dir = {});

} // namespace uka::glimmer
