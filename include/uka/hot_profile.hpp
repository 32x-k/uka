// Hot-expert profile path policy — pure host helpers shared by engine.cpp,
// main.cpp and uka-hot-profile-test (no HIP; header-only so the CPU gate can
// exercise the exact same rules).
//
// Invariants enforced here (the "bistable placement" fix):
//   * The placement input is a FROZEN, committed fixture
//     (uka-check-baseline/hot_profile.frozen). UKA_HOT_PROFILE overrides it.
//   * Learned counts are written to a SEPARATE mutable file
//     (qwen38_hot.learned.bin) which is never read back for placement unless
//     a human explicitly points UKA_HOT_PROFILE / --save-profile at it.
//   * The legacy shared-mutable qwen38_hot.bin is never read by default.
//   * --reset-profile only deletes the learned file — never the placement
//     input (frozen fixture or UKA_HOT_PROFILE target).
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace uka {

// Frozen placement profile, committed to the repo.
inline constexpr const char* kFrozenProfileRel =
    "uka-check-baseline/hot_profile.frozen";
// Mutable learned-counts sink. Never feeds placement unless explicitly
// named via UKA_HOT_PROFILE (read) or --save-profile PATH (write).
inline constexpr const char* kLearnedProfilePath =
    "/path/to/projects/uka/qwen38_hot.learned.bin";
// Superseded shared-mutable profile kept for other branches; this code
// never reads it by default (a one-line warning is printed when it exists).
inline constexpr const char* kLegacyProfilePath =
    "/path/to/projects/uka/qwen38_hot.bin";
inline constexpr const char* kFrozenProfileAbs =
    "/path/to/projects/uka/uka-check-baseline/hot_profile.frozen";

// Placement profile resolution order:
//   1. UKA_HOT_PROFILE env (non-empty) — explicit override
//   2. <cwd>/uka-check-baseline/hot_profile.frozen (worktree fixture)
//   3. /path/to/projects/uka/uka-check-baseline/hot_profile.frozen
// Falls back to (2)'s path even when absent so the "profile missing" log
// line names a stable location.
inline std::string resolve_placement_profile(const char* env_override,
                                             const std::string& cwd) {
    if (env_override && env_override[0]) return std::string(env_override);
    const std::string rel = cwd.empty()
        ? std::string(kFrozenProfileRel)
        : cwd + "/" + kFrozenProfileRel;
    if (std::filesystem::exists(rel)) return rel;
    if (std::filesystem::exists(kFrozenProfileAbs)) return kFrozenProfileAbs;
    return rel;
}

// True when the resolved placement input is *not* the legacy file while the
// legacy file still exists on disk — the one-line "you have a stale mutable
// profile" warning condition.
inline bool legacy_profile_shadowed(const std::string& placement_path) {
    std::error_code ec;
    return placement_path != kLegacyProfilePath
        && std::filesystem::exists(kLegacyProfilePath, ec);
}

// Path --reset-profile may delete: the learned file only. Returns "" when
// the delete must be refused — i.e. whenever the candidate could be a
// placement input: the resolved placement, either frozen fixture location,
// or the UKA_HOT_PROFILE target (string-equal or the same file through
// links/cwd aliasing). hot_profile.frozen is therefore never deletable.
inline std::string reset_profile_target(const std::string& learned_path,
                                        const char* env_override,
                                        const std::string& cwd) {
    if (learned_path.empty()) return {};
    std::vector<std::string> protected_paths = {
        resolve_placement_profile(env_override, cwd),
        cwd.empty() ? std::string(kFrozenProfileRel)
                    : cwd + "/" + kFrozenProfileRel,
        kFrozenProfileAbs,
    };
    if (env_override && env_override[0])
        protected_paths.emplace_back(env_override);
    const std::string a = std::filesystem::absolute(learned_path)
                              .lexically_normal().string();
    for (const std::string& p : protected_paths) {
        const std::string b = std::filesystem::absolute(p)
                                  .lexically_normal().string();
        if (a == b) return {};
        std::error_code ec;
        if (std::filesystem::equivalent(a, b, ec)) return {};
    }
    return learned_path;
}

} // namespace uka
