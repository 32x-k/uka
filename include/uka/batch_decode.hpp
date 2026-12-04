#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace uka {

inline constexpr std::size_t kPlainBatchSlots = 4;

struct BatchReq {
    std::size_t slot;
    int32_t token_id;
};

inline bool valid_plain_batch(std::span<const BatchReq> requests,
                              const std::array<int, kPlainBatchSlots>& positions,
                              int max_seq, std::size_t vocab_size) {
    if (requests.empty() || requests.size() > kPlainBatchSlots) return false;
    std::array<bool, kPlainBatchSlots> used{};
    for (const auto& req : requests) {
        if (req.slot >= used.size() || used[req.slot] || req.token_id < 0 ||
            static_cast<std::size_t>(req.token_id) >= vocab_size ||
            positions[req.slot] >= max_seq) return false;
        used[req.slot] = true;
    }
    return true;
}

} // namespace uka
