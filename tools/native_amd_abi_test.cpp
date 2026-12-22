#include "runtime/amd/abi/hsaco_allowlist.hpp"

using namespace uka::amd::abi;

static_assert(arch_traits("gfx1151")->gfx_target_version == 110501);
static_assert(arch_traits("gfx1201")->gfx_target_version == 120001);
static_assert(!arch_traits("gfx1151:xnack+"));
static_assert(allowed_kernarg_kind("global_buffer"));
static_assert(allowed_kernarg_kind("by_value"));
static_assert(allowed_kernarg_kind("hidden_global_offset_x"));
static_assert(allowed({3, true, true, true, false, false, false}));
static_assert(!allowed({4, true, true, true, false, false, false}));
static_assert(!allowed({3, true, true, true, true, false, false}));
static_assert(!allowed({3, true, true, true, false, true, false}));
static_assert(!allowed({3, true, true, true, false, false, true}));
static_assert(allowed(gfx1151, {32, 8, 65536, 0, false, false, true, true}));
static_assert(!allowed(gfx1201, {64, 8, 0, 0, false, false, true, true}));
static_assert(!allowed(gfx1201, {32, 3, 0, 0, false, false, true, true}));
static_assert(!allowed(gfx1201, {32, 8, 65537, 0, false, false, true, true}));
static_assert(!allowed(gfx1201, {32, 8, 0, 4, false, false, true, true}));
static_assert(!allowed(gfx1201, {32, 8, 0, 0, true, false, true, true}));
// Field 6 is "needs scratch for VGPR spills". A nonzero .sgpr_spill_count is
// not a rejection reason on its own: SGPR spills land in VGPR space, so the
// EXL3 matvec family runs with zero private segment despite reporting them.
static_assert(!allowed(gfx1201, {32, 8, 0, 0, false, true, true, true}));
static_assert(!allowed(gfx1201, {32, 8, 0, 0, false, false, false, true}));
static_assert(!allowed(gfx1201, {32, 8, 0, 0, false, false, true, false}));

int main() {}
