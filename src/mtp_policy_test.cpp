// CPU test for the confidence-gated MTP draft-depth policy.
#include "uka/mtp_policy.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

} // namespace

int main() {
    using uka::MtpConfidenceGate;

    MtpConfidenceGate gate(3);
    check(gate.max_k() == 3, "max_k from constructor");
    check(gate.threshold() == MtpConfidenceGate::kDefaultThreshold, "default threshold");

    // First draft gates the round.
    check(gate.speculate(0.95), "confident first draft speculates");
    check(gate.speculate(0.9), "threshold is inclusive");
    check(!gate.speculate(0.89), "unconfident first draft is a plain round");

    // The chain extends on the cumulative probability and stops at max_k.
    check(gate.extend(1, 0.97 * 0.95), "cumulative 0.92 extends");
    check(!gate.extend(1, 0.95 * 0.9), "cumulative 0.855 stops");
    check(!gate.extend(3, 1.0), "max_k caps the chain");

    // Threshold 0 degenerates to fixed depth, 1 to (almost) always plain.
    MtpConfidenceGate fixed(4, 0.0);
    check(fixed.speculate(0.0) && fixed.extend(3, 0.0) && !fixed.extend(4, 1.0), "threshold 0 is fixed depth");
    MtpConfidenceGate never(4, 1.0);
    check(!never.speculate(0.999), "threshold 1 rejects p < 1");
    MtpConfidenceGate clamp(0, 2.0);
    check(clamp.max_k() == 1 && clamp.threshold() == 1.0, "configure clamps max_k and threshold");

    gate.observe_plain();
    gate.observe_plain();
    gate.observe_spec(3, 2);
    gate.observe_spec(2, 5);   // n_acc clamps to k
    gate.observe_spec(1, -1);  // and to 0
    const auto& st = gate.stats();
    check(st.plain_rounds == 2 && st.spec_rounds == 3, "round counters");
    check(st.drafts == 6 && st.accepted == 4, "draft/accept counters");

    if (g_fail) return EXIT_FAILURE;
    std::printf("mtp_policy_test: OK\n");
    return EXIT_SUCCESS;
}
