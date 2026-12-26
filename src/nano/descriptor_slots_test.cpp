#include "descriptor_slots.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace nano::descriptor;

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (false)

namespace {

// The Nano pattern: 32 'M', 8 '*', 28 'E' and 4 ffn-only sublayers.
Request nano(uint32_t depth = 3, Quant quant = Quant::Exl3Int8,
             Phase phase = Phase::Verify) {
  Request r;
  r.gdp_layers = 32;
  r.qsa_layers = 8;
  r.routed_layers = 28;
  r.dense_layers = 4;
  r.mtp_depth = depth;
  r.quant = quant;
  r.phase = phase;
  return r;
}

void dynamic_slot_counts() {
  const Request r = nano();
  // 72 layers, four key slots each.
  CHECK(target_slots(r) == 288);
  // One draft call owns eight key slots, reserved per candidate.
  CHECK(draft_slots(r) == 8 * 3);
  const SlotPlan plan = plan_slots(r, 80, size_t(16) << 20);
  CHECK(plan.target_base == 0);
  CHECK(plan.target_slots == 288);
  CHECK(plan.draft_base == 288);
  CHECK(plan.draft_slots == 24);
  CHECK(plan.total_slots == 312);
  CHECK(plan.collision_free);
  CHECK(plan.fits);
  CHECK(plan.pool_bytes == 312 * 80);
  // The draft range is the tail, and no target index lands in it.
  CHECK(!is_draft_slot(plan, 0));
  CHECK(!is_draft_slot(plan, 287));
  CHECK(is_draft_slot(plan, 288));
  CHECK(is_draft_slot(plan, 311));
  CHECK(!slot_in_range(plan, 312));
  // The old fixed base was 384; the dynamic one must be exactly the target
  // demand, not a constant that happens to be larger.
  CHECK(plan.draft_base != 384);
}

void no_mtp_needs_no_draft_region() {
  const Request r = nano(0, Quant::Exl3Int8, Phase::Plain);
  const SlotPlan plan = plan_slots(r, 80, size_t(16) << 20);
  CHECK(plan.target_slots == 288);
  CHECK(plan.draft_slots == 0);
  CHECK(plan.draft_base == 288);
  CHECK(plan.total_slots == 288);
  CHECK(plan.collision_free);
  CHECK(plan.fits);
}

void prefill_reserves_one_draft_call() {
  const Request r = nano(3, Quant::Exl3Int8, Phase::Prefill);
  const SlotPlan plan = plan_slots(r, 80, size_t(16) << 20);
  CHECK(plan.draft_slots == 8);
  CHECK(plan.total_slots == 296);
  CHECK(plan.collision_free);
}

void quantization_padding_is_conservative() {
  const SlotPlan int8 = plan_slots(nano(3, Quant::Exl3Int8), 80, size_t(16) << 20);
  const SlotPlan mxfp4 = plan_slots(nano(3, Quant::Mxfp4), 80, size_t(16) << 20);
  const SlotPlan glimmer =
      plan_slots(nano(3, Quant::GlimmerInt4), 80, size_t(16) << 20);
  CHECK(int8.target_slots == 288);
  CHECK(mxfp4.target_slots > int8.target_slots);
  CHECK(glimmer.target_slots > int8.target_slots);
  CHECK(mxfp4.collision_free && glimmer.collision_free);
  // The padding widens each target layer's key stride.
  CHECK(mxfp4.target_slots == 72 * 5);
  CHECK(glimmer.target_slots == 72 * 5);
}

void over_capacity_fails_closed() {
  const Request r = nano();
  const SlotPlan tiny = plan_slots(r, 80, 1024);
  CHECK(!tiny.fits);
  CHECK(tiny.total_slots == 312); // the arithmetic is still reported
  CHECK(tiny.pool_bytes == 1024 + 1);
  CHECK(tiny.collision_free);

  // A shape that cannot fit even a 1 MiB pool: 4000 layers need 16000 key
  // slots, far past it at 80 bytes each.
  Request huge;
  huge.gdp_layers = 2000;
  huge.qsa_layers = 0;
  huge.routed_layers = 2000;
  huge.dense_layers = 0;
  huge.mtp_depth = 64;
  const SlotPlan plan = plan_slots(huge, 80, size_t(1) << 20);
  CHECK(!plan.fits);
  CHECK(plan.total_slots > 512); // no hard-coded 512 ceiling
  CHECK(plan.draft_base == plan.target_slots);
  CHECK(plan.collision_free);

  // Zero stride or zero slots can never claim a fit.
  CHECK(!plan_slots(r, 0, size_t(16) << 20).fits);
  Request empty;
  CHECK(!plan_slots(empty, 80, size_t(16) << 20).fits);
}

struct FakeJob {
  const void *a;
  const void *b;
  int rows;
  int cols;
};

void immutable_skips_the_comparison() {
  Slot slot;
  Epoch epoch;
  epoch.note(1);
  FakeJob job{nullptr, nullptr, 4, 8};
  CHECK(needs_upload(slot, Class::Immutable, epoch.value, &job, sizeof(job)));
  // A second submit at the same epoch is trusted without looking at the bytes:
  // the classification is the submit site's promise that the array is fixed.
  FakeJob changed{reinterpret_cast<const void *>(0x1234), nullptr, 4, 8};
  CHECK(!needs_upload(slot, Class::Immutable, epoch.value, &changed,
                      sizeof(changed)));
  // A new epoch is the invalidation: the same bytes are uploaded again.
  epoch.bump();
  CHECK(needs_upload(slot, Class::Immutable, epoch.value, &job, sizeof(job)));
}

void partial_compares_only_its_window() {
  Slot slot;
  Epoch epoch;
  epoch.note(1);
  FakeJob job{nullptr, nullptr, 4, 8};
  const PartialRange window{0, offsetof(FakeJob, rows)};
  CHECK(needs_upload(slot, Class::Partial, epoch.value, &job, sizeof(job),
                     window));
  // A shape tail change is outside the window and is ignored.
  FakeJob tail{nullptr, nullptr, 8, 16};
  CHECK(!needs_upload(slot, Class::Partial, epoch.value, &tail, sizeof(tail),
                      window));
  // A pointer change is inside the window and forces the upload.
  FakeJob pointer{reinterpret_cast<const void *>(0x10), nullptr, 4, 8};
  CHECK(needs_upload(slot, Class::Partial, epoch.value, &pointer, sizeof(pointer),
                     window));
  // The shadow now holds the new pointer, so repeating it is a skip.
  CHECK(!needs_upload(slot, Class::Partial, epoch.value, &pointer,
                      sizeof(pointer), window));
}

void partial_covers_every_record_in_a_batch() {
  struct Job {
    const void *p;
    int rows, cols;
  };
  Slot slot;
  Epoch epoch;
  epoch.note(1);
  Job jobs[2]{{reinterpret_cast<const void *>(0x10), 4, 8},
              {reinterpret_cast<const void *>(0x20), 4, 8}};
  const PartialRange window{0, offsetof(Job, rows), sizeof(Job)};
  CHECK(needs_upload(slot, Class::Partial, epoch.value, jobs, sizeof(jobs),
                     window));
  // The first job is unchanged but the second points at a different matrix, so
  // the whole array has to be uploaded.
  jobs[1].p = reinterpret_cast<const void *>(0x30);
  CHECK(needs_upload(slot, Class::Partial, epoch.value, jobs, sizeof(jobs),
                     window));
  CHECK(!needs_upload(slot, Class::Partial, epoch.value, jobs, sizeof(jobs),
                      window));
}

void dynamic_compares_the_whole_array() {
  Slot slot;
  Epoch epoch;
  epoch.note(1);
  FakeJob job{nullptr, nullptr, 4, 8};
  CHECK(needs_upload(slot, Class::Dynamic, epoch.value, &job, sizeof(job)));
  CHECK(!needs_upload(slot, Class::Dynamic, epoch.value, &job, sizeof(job)));
  FakeJob tail{nullptr, nullptr, 8, 8};
  CHECK(needs_upload(slot, Class::Dynamic, epoch.value, &tail, sizeof(tail)));
}

void epoch_bumps_on_real_events() {
  Epoch epoch;
  epoch.note(1);
  const uint32_t first = epoch.value;
  epoch.note(1);
  CHECK(epoch.value == first); // same pass shape keeps the slots
  epoch.note(8);               // prefill chunk after a decode step
  CHECK(epoch.value != first);
  const uint32_t second = epoch.value;
  epoch.bump(); // reallocation / reset / plan change
  CHECK(epoch.value != second);
  // 0 is reserved for "never uploaded"; wrapping must not produce it.
  epoch.value = 0xffffffffu;
  epoch.bump();
  CHECK(epoch.value == 1);
}

void invalidation_forces_reupload() {
  Slot slot;
  Epoch epoch;
  epoch.note(1);
  FakeJob job{nullptr, nullptr, 4, 8};
  CHECK(needs_upload(slot, Class::Immutable, epoch.value, &job, sizeof(job)));
  std::vector<Slot> slots(2);
  slots[0] = slot;
  slots[1] = slot;
  invalidate_all(slots);
  for (const auto &s : slots)
    CHECK(!s.valid);
  CHECK(needs_upload(slots[0], Class::Immutable, epoch.value, &job,
                     sizeof(job)));
}

} // namespace

int main() {
  static_assert(bank(1, false) == Bank::Plain);
  static_assert(bank(2, false) == Bank::Verify2);
  static_assert(bank(4, false) == Bank::Verify4);
  static_assert(bank(2, true) == Bank::Prefill);
  static_assert(bank(4, true) != Bank::Draft);
  dynamic_slot_counts();
  no_mtp_needs_no_draft_region();
  prefill_reserves_one_draft_call();
  quantization_padding_is_conservative();
  over_capacity_fails_closed();
  immutable_skips_the_comparison();
  partial_compares_only_its_window();
  partial_covers_every_record_in_a_batch();
  dynamic_compares_the_whole_array();
  epoch_bumps_on_real_events();
  invalidation_forces_reupload();
}
