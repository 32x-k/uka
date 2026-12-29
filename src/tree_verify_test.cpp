// No GPU required. Only this executable replaces the event calls.
#include "engine_internal.hpp"
#include "engine_verify_groups.hpp"

#include <memory>
#include <stdexcept>

namespace {
enum class Fault { none, record, query, wait, sync, publish };
Fault fault;
int records, queries;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void verify_counts_test() {
    using uka::engine_detail::tally_verify_routes;
    uint64_t counts[] = {1, 3, 5, 3, 2, 1};
    const int32_t routes[] = {2, 2, -1, 0, 0, 3, 1, 0};
    for (int l = 0; l < 2; ++l)
        tally_verify_routes({counts + 3 * l, 3}, {routes + 4 * l, 4});
    const uint64_t expected[] = {2, 3, 7, 5, 3, 1};
    check(std::ranges::equal(counts, expected), "deferred counts per layer");
}

void routing_test() {
    using uka::engine_detail::Exl3TreeRouting;
    uka::LayerWeights layer;
    uka::Exl3Expert expert{};
    int32_t slot = 0;
    layer.m1_experts = &expert;
    layer.m1_hot_slot = &slot;
    unsetenv("UKA_EXL3_MOE_PERTOKEN");
    unsetenv("UKA_EXL3_TREE_DEVICE_GROUP");
    check(Exl3TreeRouting{}.on_device(layer), "all hot");
    setenv("UKA_EXL3_TREE_DEVICE_GROUP", "0", 1);
    check(!Exl3TreeRouting{}.on_device(layer), "CPU grouping must prevent capture");
    unsetenv("UKA_EXL3_TREE_DEVICE_GROUP");
    setenv("UKA_EXL3_MOE_PERTOKEN", "1", 1);
    check(!Exl3TreeRouting{}.on_device(layer), "per-token routing must prevent capture");
    unsetenv("UKA_EXL3_MOE_PERTOKEN");
    check(!Exl3TreeRouting{.host_observer = true}.on_device(layer), "host trace");
    layer.m1_has_cold = true;
    check(!Exl3TreeRouting{}.on_device(layer), "missing helper");
    Exl3TreeRouting dual{.helper = true};
    check(dual.on_device(layer), "dual GPU");
    layer.m1_hot_slot = nullptr;
    check(!dual.on_device(layer), "missing slot map");
}
} // namespace

extern "C" {
hipError_t __wrap_hipEventRecord(hipEvent_t, hipStream_t) {
    ++records;
    return fault == Fault::record || (fault == Fault::publish && records == 2)
        ? hipErrorInvalidValue : hipSuccess;
}
hipError_t __wrap_hipEventQuery(hipEvent_t) {
    if (++queries == 1) return hipErrorNotReady;
    return fault == Fault::query ? hipErrorInvalidValue : hipSuccess;
}
hipError_t __wrap_hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) {
    return fault == Fault::wait ? hipErrorInvalidValue : hipSuccess;
}
hipError_t __wrap_hipEventSynchronize(hipEvent_t) {
    return fault == Fault::sync ? hipErrorInvalidValue : hipSuccess;
}
}

namespace uka {
struct TreeVerifyTestAccess {
    static void run(Fault injection, bool commit) {
        auto engine = std::make_unique<UkaEngine>();
        auto& e = *engine;
        std::string err;
        fault = injection;
        records = queries = 0;
        bool ok;
        if (commit) {
            // Zero layers isolates the commit protocol from kernel launches.
            const_cast<Qwen4ExpConfig&>(e.model_.config()).block_count = 0;
            int32_t position = -1;
            e.v_shared_.host_ptr = e.vs_d0_ = e.vs_commit_pos_ = &position;
            e.parity_pool_ = true;
            e.gdn_commit_stream_ = reinterpret_cast<hipStream_t>(&position);
            TreeSpec spec{};
            spec.tokens[0] = 42;
            spec.path_indices[0] = 0;
            ok = e.commit_tree_state(spec, 1, 0, nullptr, err);
            e.gdn_commit_stream_ = nullptr;
            e.v_shared_.host_ptr = nullptr;
            check(e.cur_pos_ == int(ok) && e.gdn_parity_ == int(ok) &&
                  e.ple_prev_[1] == (ok ? 42 : -1), "commit state advanced on failure");
        } else {
            ok = e.wait_tree_predictions(nullptr, err);
            check(queries == (fault == Fault::record ? 0 : 2), "prediction query sequence");
        }
        check(ok == (fault == Fault::none) && ok == err.empty(), "event status propagation");
        check(e.require_valid_state(err) == ok, "failed state must reject reuse");
    }
};
} // namespace uka

int main() try {
    routing_test();
    verify_counts_test();
    for (auto f : {Fault::none, Fault::record, Fault::query})
        uka::TreeVerifyTestAccess::run(f, false);
    for (auto f : {Fault::none, Fault::record, Fault::wait, Fault::sync, Fault::publish})
        uka::TreeVerifyTestAccess::run(f, true);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
