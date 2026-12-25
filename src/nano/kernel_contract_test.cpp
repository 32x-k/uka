#include "hcp_op_registry.hpp"
#include <cstdio>

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                  \
      return 1;                                                                \
    }                                                                          \
  } while (false)

int main() {
  using namespace nano::hcp::foundation;
  using namespace uka::kernel;
  for (auto a : registry) {
    CHECK(compatible(a, a));
    for (auto b : registry)
      CHECK(compatible(a, b) == (a.profile == b.profile));
    auto mismatch = [&](auto member, auto value) {
      auto b = a;
      b.*member = value;
      return !compatible(a, b) && !compatible(b, b);
    };
    const auto &other = registry[a == registry.front() ? 1 : 0];
    CHECK(mismatch(&Arithmetic::order, other.order));
    CHECK(mismatch(&Arithmetic::product, other.product));
    CHECK(mismatch(&Arithmetic::partial, Partial::F16));
    CHECK(mismatch(&Arithmetic::reduction, other.reduction));
    CHECK(mismatch(&Arithmetic::rounding, other.rounding));
    CHECK(mismatch(&Arithmetic::hadamard, 64u));
    CHECK(mismatch(&Arithmetic::wave, 64u));
    CHECK(mismatch(&Arithmetic::exchange, other.exchange));
    CHECK(mismatch(&Arithmetic::nan, Nan::Ignore));
    CHECK(mismatch(&Arithmetic::zero, Zero::Canonical));

    const auto op = a.profile == Profile::Exl3Gemv      ? Op::MatVec
                    : a.profile == Profile::Exl3Prefill ? Op::Dense
                    : a.profile == Profile::DsaScore    ? Op::DsaScore
                                                        : Op::GdnStep;
    const bool projection = op == Op::MatVec || op == Op::Dense;
    const Encoding enc{QuantFormat::Exl3Int8, 7, 128, 64};
    const View v{{1, 1, 8192, 64, nano::hcp::Device::R9700},
                 enc,
                 projection ? Layout::Exl3Trellis : Layout::RowMajor,
                 128,
                 128,
                 0,
                 64};
    Contract c{op,
               Arch::gfx1201,
               op == Op::Dense ? PlanPhase::Prefill : PlanPhase::Decode,
               Precision::StrictLossless,
               nano::hcp::ExecutionMode::HostDriven,
               enc,
               v.layout,
               1,
               2,
               3,
               a};
    StrictTuningRegistry reg;
    Kernel k{9, c, 128, 128, 128, 64, false, Resources{}};
    CHECK(!reg.add(k));
    const Parity ok{9, 2, 3, 256, 256, true, true};
    for (int i = 0; i < 7; ++i) {
      auto bad = ok;
      switch (i) {
      case 0:
        ++bad.kernel;
        break;
      case 1:
        ++bad.build;
        break;
      case 2:
        ++bad.reference;
        break;
      case 3:
        --bad.greedy_matches;
        break;
      case 4:
        ++bad.greedy_total;
        break;
      case 5:
        bad.output_bits_equal = false;
        break;
      case 6:
        bad.completed = false;
        break;
      }
      k.parity = bad;
      CHECK(!reg.add(k));
    }
    k.parity = ok;
    k.contract.precision = Precision::ApproxPrefill;
    CHECK(!reg.add(k));
    k.contract = c;
    if (projection) {
      k.contract.phase =
          op == Op::Dense ? PlanPhase::Decode : PlanPhase::Prefill;
      CHECK(!reg.add(k));
      k.contract = c;
    }
    k.contract.arithmetic.reset();
    CHECK(!reg.add(k));
    k.contract.arithmetic = other;
    CHECK(!reg.add(k));
    k.contract.arithmetic = a;
    k.contract.arithmetic->wave = 64;
    CHECK(!reg.add(k));
    CHECK(reg.candidates(c, v, false).empty());
    k.contract = c;
    CHECK(reg.add(k));
    CHECK(reg.candidates(c, v, false) == std::vector<uint64_t>{9});
    auto legacy = c;
    legacy.arithmetic.reset();
    CHECK(reg.candidates(legacy, v, false).empty());
    auto stale = c;
    ++stale.build;
    CHECK(reg.candidates(stale, v, false).empty());
    c.arithmetic->wave = 64;
    CHECK(reg.candidates(c, v, false).empty());
  }
}
