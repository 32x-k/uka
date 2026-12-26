#include "hcp_memory_lifecycle.hpp"
#include "hcp_op_registry.hpp"
#include "hcp_state_tx.hpp"

#include <cstdio>
#include <cstdlib>

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (false)

namespace {
using namespace nano::hcp;
using namespace nano::hcp::foundation;

constexpr Allocation arena{1, 7, 1024, 64, Device::R9700};
constexpr Encoding mx{QuantFormat::Mxfp4, 8, 32, 17};
constexpr View view{arena, mx, Layout::BlockedMX, 4, 128, 0, 128};

void registry() {
  Registry reg;
  Contract c{Op::MatVec,
             Arch::gfx1201,
             PlanPhase::Decode,
             Precision::StrictLossless,
             ExecutionMode::HostDriven,
             mx,
             Layout::BlockedMX,
             12,
             23,
             34};
  Kernel k{1, c, 4, 8, 64, 64, false, Resources{}};
  CHECK(reg.add(k));
  CHECK(!reg.add(k));
  k.id = 2;
  k.allows_alias = true;
  CHECK(reg.add(k));
  k.id = 3;
  k.measured.reset();
  CHECK(!reg.add(k));
  k.measured = Resources{1, 16};
  CHECK(reg.add(k));
  CHECK((reg.candidates(c, view, false) == std::vector<uint64_t>{1, 2}));
  CHECK(reg.candidates(c, view, true) == std::vector<uint64_t>{2});
  CHECK(reg.candidates(c, view, false, {1, 0}).size() == 2);
  CHECK(reg.candidates(c, view, false, {0, 16}).size() == 2);
  CHECK(reg.candidates(c, view, false, {1, 16}).size() == 3);
  auto miss = [&](Contract other) {
    CHECK(reg.candidates(other, view, false).empty());
  };
  auto other = c;
  ++other.abi;
  miss(other);
  other = c;
  ++other.reference;
  miss(other);
  other = c;
  ++other.build;
  miss(other);
  other = c;
  other.op = Op::Moe;
  miss(other);
  other = c;
  other.mode = ExecutionMode::Hybrid;
  miss(other);
  other = c;
  other.arch = Arch::gfx1151;
  miss(other);
  k.id = 4;
  k.measured = Resources{};
  k.contract = other;
  k.contract.precision = Precision::ApproxPrefill;
  CHECK(!reg.add(k));
  k.contract.phase = PlanPhase::Verify;
  CHECK(!reg.add(k));
  k.contract.phase = PlanPhase::Prefill;
  CHECK(reg.add(k));
  auto v = view;
  CHECK(reg.candidates(k.contract, v, false).empty());
  v.allocation.device = Device::Igpu;
  CHECK(reg.candidates(k.contract, v, false) == std::vector<uint64_t>{4});
  v = view;
  v.rows = 3;
  CHECK(reg.candidates(c, v, false).empty());
  v = view;
  v.cols = 96;
  CHECK(reg.candidates(c, v, false).empty());
  v = view;
  v.offset = 32;
  CHECK(reg.candidates(c, v, false).empty());
  v = view;
  v.layout = Layout::Striped;
  CHECK(reg.candidates(c, v, false).empty());
  v = view;
  ++v.encoding.metadata;
  CHECK(reg.candidates(c, v, false).empty());
  k.id = 5;
  k.col_multiple = 0;
  CHECK(!reg.add(k));
  k.col_multiple = 1;
  k.min_rows = 9;
  CHECK(!reg.add(k));
}

void layouts() {
  auto cost = conversion(view, view);
  CHECK(cost && cost->kind == Conversion::None && !cost->read_bytes &&
        !cost->write_bytes && !cost->transfer_bytes);
  auto v = view;
  ++v.allocation.epoch;
  CHECK(!conversion(view, v));
  v = view;
  v.offset = 64;
  CHECK(!conversion(view, v));
  v.allocation.id = 2;
  cost = conversion(view, v);
  CHECK(cost && cost->kind == Conversion::Copy && cost->read_bytes == 272 &&
        cost->write_bytes == 272 && !cost->transfer_bytes);
  v.layout = Layout::Striped;
  v.allocation.device = Device::Igpu;
  CHECK(!conversion(view, v));
  cost = conversion(view, v, true);
  CHECK(cost && cost->kind == Conversion::Repack &&
        cost->transfer_bytes == 272);
  ++v.encoding.metadata;
  CHECK(!conversion(view, v, true));
  v.encoding.quant = QuantFormat::Exl3Int8;
  v.layout = Layout::Exl3Trellis;
  CHECK(v.payload() && !conversion(view, v, true));
  v.layout = Layout::PackedQ4;
  CHECK(!v.payload());
  v.encoding.quant = QuantFormat::GlimmerInt4;
  CHECK(v.payload());
  v.layout = Layout::RowMajor;
  CHECK(v.payload());
  v = view;
  v.stride = 67;
  CHECK(!v.payload());
  v = view;
  v.cols = 127;
  CHECK(!v.payload());
  v = view;
  v.allocation.bytes = 452;
  CHECK(v.payload());
  --v.allocation.bytes;
  CHECK(!conversion(v, v));
  v = view;
  v.offset = UINT64_MAX;
  CHECK(!v.payload());
  v = view;
  v.stride = UINT64_MAX;
  CHECK(!v.payload());
  v = view;
  v.allocation.epoch = 0;
  CHECK(!v.payload());
  CHECK(!view.payload(3) && !view.payload(128));
}

void lifetimes() {
  struct ScratchArena {
    float storage[12];
    size_t used = 0;
    float *alloc(size_t bytes) {
      auto *ptr = storage + used;
      used += bytes / sizeof(float);
      return ptr;
    }
  } scratch;
  SerialScratch pair{16, 32};
  float *a, *b;
  pair.allocate(scratch, a, b, true);
  CHECK(a == b && scratch.used == 8 && pair.saved() == 16);
  scratch.used = 0;
  pair.allocate(scratch, a, b, false);
  CHECK(a + 4 == b && scratch.used == 12);
  ReusePool pool;
  CHECK(pool.insert(arena));
  auto duplicate = arena;
  ++duplicate.epoch;
  CHECK(!pool.insert(duplicate));
  constexpr auto dev = Device::R9700;
  constexpr Lifetime both{1, 4, 3};
  CHECK(!pool.acquire(dev, 1025, 64, both));
  CHECK(!pool.acquire(dev, 1, 128, both));
  CHECK(!pool.acquire(dev, 1, 3, both));
  CHECK(!pool.acquire(Device::Igpu, 1, 1, both));
  CHECK(!pool.acquire(dev, 1, 1, {4, 1, 3}));
  CHECK(!pool.acquire(dev, 1, 1, {1, 4, 0}));
  CHECK(pool.acquire(dev, 1024, 64, both) == arena);
  CHECK(!pool.retire(arena, 5));
  CHECK(!pool.complete(arena, 4));
  CHECK(pool.complete(arena, 1));
  CHECK(!pool.complete(arena, 1));
  // A timed-out branch still owns the slot even past the last step.
  CHECK(!pool.retire(arena, UINT64_MAX));
  CHECK(!pool.acquire(dev, 1, 1, {5, 6, 1}));
  CHECK(pool.complete(arena, 2));
  CHECK(!pool.retire(arena, 3));
  CHECK(pool.retire(arena, 4));
  CHECK(!pool.retire(arena, 4));
  CHECK(!pool.acquire(dev, 1, 1, {4, 5, 1}));
  auto next = pool.acquire(dev, 1, 1, {5, 5, 1});
  CHECK(next && next->epoch == arena.epoch + 1);
  CHECK(!pool.complete(arena, 1) && !pool.retire(arena, 5));
  CHECK(pool.complete(*next, 1) && pool.retire(*next, 5));
  ReusePool exhausted;
  auto last = arena;
  last.epoch = UINT64_MAX;
  CHECK(exhausted.insert(last));
  CHECK(exhausted.acquire(dev, 1, 1, both) == last);
  CHECK(exhausted.complete(last, 3) && exhausted.retire(last, 4));
  CHECK(!exhausted.acquire(dev, 1, 1, {5, 6, 1}));
}

void transactions() {
  constexpr State base{{1, 2, 3, 4}, 7, 3, 123, 4, false};
  constexpr State prefix{{5, 6, 7, 8}, 9, 1, 456, 2, false};
  StateTx tx(11, base, 11, 4);
  CHECK(!tx.begin(0) && !tx.begin(5));
  auto a = tx.begin(3);
  CHECK(a && !tx.begin(1));
  CHECK(!tx.rollback(*a, false) && !tx.can_resume());
  CHECK(!tx.commit(*a, 2, prefix, true, true));
  CHECK(tx.rollback(*a, true) && tx.state() == base && tx.can_resume());
  auto rejected = tx.begin(3);
  CHECK(rejected && !tx.commit(*rejected, 2, prefix, false, true));
  CHECK(!tx.commit(*rejected, 2, prefix, true, true));
  CHECK(tx.rollback(*rejected, true) && tx.state() == base);
  auto b = tx.begin(3);
  CHECK(b && !tx.rollback(*a, true) && !tx.commit(*a, 2, prefix, true, true));
  CHECK(!tx.commit({12, b->epoch}, 2, prefix, true, true));
  CHECK(!tx.commit(*b, 2, prefix, true, false));
  CHECK(!tx.commit(*b, 0, base, true, true));
  CHECK(!tx.commit(*b, 4, prefix, true, true));
  auto bad = prefix;
  bad.banks.gdp = 0;
  CHECK(!tx.commit(*b, 2, bad, true, true));
  bad = prefix;
  bad.banks.conv = base.banks.conv;
  CHECK(!tx.commit(*b, 2, bad, true, true));
  bad = prefix;
  ++bad.ring;
  CHECK(!tx.commit(*b, 2, bad, true, true));
  bad = prefix;
  ++bad.remaining;
  CHECK(!tx.commit(*b, 2, bad, true, true));
  bad = prefix;
  ++bad.position;
  CHECK(!tx.commit(*b, 2, bad, true, true));
  CHECK(tx.state() == base);
  CHECK(tx.commit(*b, 2, prefix, true, true) && tx.state() == prefix);
  CHECK(!tx.commit(*b, 2, prefix, true, true) && !tx.rollback(*b, true));
  auto c = tx.begin(2);
  constexpr State end{{9, 10, 11, 12}, 11, 3, 789, 0, false};
  CHECK(c && tx.commit(*c, 2, end, true, true));
  CHECK(!tx.begin(1) && tx.state() == end);
  StateTx plain(12, base, 8, 4);
  CHECK(!plain.begin(2));
  auto d = plain.begin(1);
  constexpr State eos{{5, 6, 7, 8}, 8, 0, 321, 3, true};
  CHECK(d && plain.commit(*d, 1, eos, true, true) && !plain.can_resume());
  StateTx stopped(13, eos, 20, 4);
  CHECK(!stopped.begin(1));
}
} // namespace

int main() {
  registry();
  layouts();
  lifetimes();
  transactions();
}
