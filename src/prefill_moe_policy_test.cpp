#include "uka/prefill_moe_policy.hpp"

namespace {

constexpr int32_t all_hot[] = {2, 0, 1};
constexpr int32_t one_cold[] = {2, -1, 0};

static_assert(uka::prefill_all_experts_resident(all_hot, 3));
static_assert(!uka::prefill_all_experts_resident(one_cold, 3));
static_assert(!uka::prefill_all_experts_resident(all_hot, 4));
static_assert(!uka::prefill_all_experts_resident(all_hot, 2));
static_assert(!uka::prefill_all_experts_resident({}, 0));

} // namespace

int main() {}
