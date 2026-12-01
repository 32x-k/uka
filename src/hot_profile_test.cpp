// CPU test for include/uka/hot_profile.hpp — the placement-profile path
// policy that keeps the parity baseline reproducible:
//
//   * default placement = <cwd>/uka-check-baseline/hot_profile.frozen, then
//     the main-checkout fixture; UKA_HOT_PROFILE always overrides
//   * the learned-counts sink (qwen38_hot.learned.bin) is a separate path
//   * --reset-profile may delete ONLY the learned file — never the frozen
//     fixture and never whatever UKA_HOT_PROFILE points at
//
// Fixture dirs are created under <cwd>/uka_hot_profile_test_scratch and
// removed on exit. Exit 0 iff every check passes.

#include "uka/hot_profile.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static int g_pass = 0, g_fail = 0;

static void check(bool cond, const char* name, const std::string& detail = "") {
    if (cond) { ++g_pass; std::printf("  PASS %s\n", name); }
    else { ++g_fail; std::printf("  FAIL %s  %s\n", name, detail.c_str()); }
}

int main() {
    namespace fs = std::filesystem;
    const fs::path scratch =
        fs::current_path() / "uka_hot_profile_test_scratch";
    std::error_code ec;
    fs::remove_all(scratch, ec);
    const fs::path wt = scratch / "wt";           // worktree with fixture
    const fs::path bare = scratch / "bare";        // dir without fixture
    const fs::path fx = wt / uka::kFrozenProfileRel;
    fs::create_directories(fx.parent_path());
    fs::create_directories(bare);
    { std::ofstream(fx, std::ios::binary) << "frozen-counts"; }
    const fs::path other = scratch / "other.bin";
    { std::ofstream(other, std::ios::binary) << "override"; }

    // --- placement resolution ------------------------------------------- //
    check(uka::resolve_placement_profile(other.c_str(), wt.string())
              == other.string(),
          "env override wins over cwd fixture");
    check(uka::resolve_placement_profile(nullptr, wt.string())
              == (wt / uka::kFrozenProfileRel).string(),
          "default resolves to cwd frozen fixture");
    check(uka::resolve_placement_profile("", wt.string())
              == (wt / uka::kFrozenProfileRel).string(),
          "empty env treated as unset");
    const std::string bare_def =
        uka::resolve_placement_profile(nullptr, bare.string());
    check(bare_def == uka::kFrozenProfileAbs
              || bare_def == (bare / uka::kFrozenProfileRel).string(),
          "no cwd fixture -> main-checkout fixture or stable default",
          bare_def);
    check(uka::resolve_placement_profile(nullptr, bare.string())
              != uka::kLegacyProfilePath,
          "default never resolves to legacy qwen38_hot.bin");
    check(uka::resolve_placement_profile(uka::kLegacyProfilePath,
                                         wt.string())
              == uka::kLegacyProfilePath,
          "explicit UKA_HOT_PROFILE may still name the legacy file");

    // --- learned sink separation ----------------------------------------- //
    check(std::string(uka::kLearnedProfilePath)
              != uka::resolve_placement_profile(nullptr, wt.string()),
          "learned sink != default placement path");
    check(std::string(uka::kLearnedProfilePath) != uka::kFrozenProfileAbs
              && std::string(uka::kLearnedProfilePath)
                     != uka::kLegacyProfilePath,
          "learned sink is its own file");

    // --- --reset-profile target ------------------------------------------ //
    const char* envp = other.c_str();   // UKA_HOT_PROFILE=<other>
    check(uka::reset_profile_target(uka::kLearnedProfilePath, envp,
                                    wt.string())
              == uka::kLearnedProfilePath,
          "reset deletes the learned file");
    check(uka::reset_profile_target(other.string(), envp, wt.string()).empty(),
          "reset refuses the UKA_HOT_PROFILE file");
    check(uka::reset_profile_target(fx.string(), envp, wt.string()).empty(),
          "reset refuses hot_profile.frozen even under an env override");
    check(uka::reset_profile_target(fx.string(), nullptr, wt.string()).empty(),
          "reset refuses the frozen fixture (default placement)");
    check(uka::reset_profile_target(uka::kFrozenProfileAbs, nullptr,
                                    bare.string()).empty() ||
          !fs::exists(uka::kFrozenProfileAbs),
          "reset refuses the main-checkout fixture too");
    check(uka::reset_profile_target(uka::kLegacyProfilePath, nullptr,
                                    wt.string())
              == uka::kLegacyProfilePath,
          "reset may delete legacy only via an explicit learned path");
    check(uka::reset_profile_target("", nullptr, wt.string()).empty(),
          "empty learned path -> no target");
    check(fs::exists(fx) && fs::exists(other),
          "no probe deleted a fixture file");

    // --- legacy shadow warning condition --------------------------------- //
    check(!uka::legacy_profile_shadowed(uka::kLegacyProfilePath),
          "legacy-as-placement -> no shadow warning");
    const bool legacy_exists = fs::exists(uka::kLegacyProfilePath);
    check(uka::legacy_profile_shadowed(fx.string()) == legacy_exists,
          "shadow warning iff legacy exists and is not the input");

    fs::remove_all(scratch, ec);
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
