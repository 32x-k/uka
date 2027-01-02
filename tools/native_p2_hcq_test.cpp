#include "hcq_template.hpp"
#include "submission.hpp"

#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace uka::amd;

namespace {
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

hcq::TemplateStep test_step(size_t index) {
  return {0x0000abcd00000100ull + index * 256,
          1,
          4,
          0x40,
          0,
          32,
          64,
          1024,
          {uint32_t(index + 1), 1, 1},
          {64, 1, 1}};
}

std::vector<hcq::TemplateStep> test_steps() {
  std::vector<hcq::TemplateStep> steps;
  for (size_t i = 0; i < 4; ++i)
    steps.push_back(test_step(i));
  return steps;
}

void test_generation_slots() {
  GenerationSlots slots(1);
  const auto first = slots.acquire(0);
  require(first && first->first == 0 && first->second == 1,
          "first generation slot was not acquired");
  require(slots.patch_allowed(0, 1, 0),
          "initial generation was not patchable at retirement zero");
  require(!slots.patch_allowed(0, 2, 0),
          "generation tag mismatch was patchable");
  slots.publish(0, 1, 7);
  require(!slots.acquire(0), "in-flight generation slot was reacquired");
  require(!slots.patch_allowed(0, 1, 0),
          "in-flight generation slot was patchable");
  require(!slots.acquire(6),
          "generation slot became retired before its completion fence");
  const auto second = slots.acquire(7);
  require(second && second->first == 0 && second->second == 2,
          "retired generation slot was not reacquired with a new tag");
  require(slots.patch_allowed(0, 2, 7),
          "retired generation slot was not patchable");
  require(!slots.patch_allowed(0, 1, 7),
          "stale generation tag remained patchable");
  slots.publish(0, 2, 9);
  require(slots.oldest_in_flight() == 9 && slots.in_flight() == 1,
          "generation slot publication state is incorrect");
  slots.retire(9);
  require(slots.in_flight() == 0,
          "generation slot did not retire at its exact fence");

  GenerationSlots ring(2);
  const auto r0 = ring.acquire(0);
  require(r0 && r0->first == 0, "generation ring did not start at slot zero");
  ring.publish(r0->first, r0->second, 1);
  const auto r1 = ring.acquire(0);
  require(r1 && r1->first == 1, "generation ring did not advance while busy");
  ring.publish(r1->first, r1->second, 2);
  const auto r2 = ring.acquire(2);
  require(r2 && r2->first == 0 && r2->second == 2,
          "generation ring did not reuse a retired slot in ring order");
}

void test_template(uint32_t arch) {
  const auto steps = test_steps();
  hcq::TemplateImage image(arch, steps);
  require(image.step_count() == steps.size(), "wrong HCQ template step count");
  require(image.dword_count() ==
              steps.size() * (hcq::dispatch_dwords + hcq::barrier_dwords) +
                  hcq::signal_dwords,
          "wrong HCQ template dword count");
  require(image.kernarg_bytes() <= hcq::kernarg_page_bytes,
          "HCQ kernarg layout exceeds one page");
  require(image.kernarg_offset(0) == 0 && image.kernarg_offset(1) == 64,
          "HCQ kernarg alignment is incorrect");
  const auto original = image.words();
  const uint64_t original_hash = image.hash();

  std::array<uint32_t, 1024> ib{};
  std::array<std::byte, 4096> kernarg{};
  std::array<uint64_t, 4> entries{};
  for (size_t i = 0; i < entries.size(); ++i)
    entries[i] = steps[i].entry + 0x2000;
  constexpr uint64_t kernarg_base = 0x0000beef00000000ull;
  constexpr uint64_t fence_address = 0x0000cafe00000100ull;
  image.materialize(ib, entries, kernarg_base, fence_address);
  require(image.words() == original && image.hash() == original_hash,
          "materialization mutated the immutable HCQ template");

  for (size_t step = 0; step < steps.size(); ++step) {
    const size_t base = image.packet_offset(step);
    const uint64_t shifted = entries[step] >> 8;
    const uint64_t step_kernarg = kernarg_base + image.kernarg_offset(step);
    require(image.packet_dwords(step) ==
                (step + 1 == steps.size()
                     ? hcq::dispatch_dwords + hcq::barrier_dwords + hcq::signal_dwords
                     : hcq::dispatch_dwords + hcq::barrier_dwords),
            "HCQ step packet stride is incorrect");
    require(ib[base + hcq::entry_lo_dword] == uint32_t(shifted) &&
                ib[base + hcq::entry_hi_dword] == uint32_t(shifted >> 32),
            "HCQ shader entry relocation is incorrect");
    require(ib[base + hcq::kernarg_lo_dword] == uint32_t(step_kernarg) &&
                ib[base + hcq::kernarg_hi_dword] == uint32_t(step_kernarg >> 32),
            "HCQ kernarg relocation is incorrect");
    require(hcq::kernarg_lo_dword == 37 && hcq::kernarg_hi_dword == 38,
            "HCQ kernarg relocation no longer targets COMPUTE_USER_DATA_0");
    if (step + 1 == steps.size()) {
      require(ib[base + hcq::signal_address_lo_dword] ==
                      uint32_t(fence_address) &&
                  ib[base + hcq::signal_address_hi_dword] ==
                      uint32_t(fence_address >> 32),
              "HCQ completion signal relocation is incorrect");
      require(ib[base + hcq::signal_value_dword] == 0,
              "HCQ initial completion value is incorrect");
    }
    const size_t barrier = base + hcq::dispatch_dwords;
    require(ib[barrier] == abi::packet3(0x46, 1) &&
                ib[barrier + 1] == (7u | (4u << 8)),
            "HCQ execution barrier is incorrect");
  }

  const auto materialized = ib;
  const std::array<uint64_t, 4> arguments{0x1122334455667788ull, 0x99aabbccddee0011ull,
                                          136, 0x51c0};
  image.patch_arguments(kernarg, 2, arguments);
  const auto *patched = reinterpret_cast<const uint64_t *>(
      kernarg.data() + image.kernarg_offset(2));
  for (size_t i = 0; i < arguments.size(); ++i)
    require(patched[i] == arguments[i], "HCQ kernarg payload patch mismatch");
  const auto *untouched = reinterpret_cast<const uint64_t *>(
      kernarg.data() + image.kernarg_offset(1));
  require(untouched[0] == 0 && untouched[3] == 0,
          "HCQ kernarg patch crossed into another step");

  image.patch_grid(ib, 1, {3, 2, 1});
  const size_t grid_base = image.packet_offset(1);
  require(ib[grid_base + hcq::grid_x_dword] == 3 &&
              ib[grid_base + hcq::grid_y_dword] == 2 &&
              ib[grid_base + hcq::grid_z_dword] == 1,
          "HCQ dynamic grid patch mismatch");
  for (size_t step = 0; step < steps.size(); ++step)
    for (size_t word = 0; word < image.packet_dwords(step); ++word) {
      const size_t absolute = image.packet_offset(step) + word;
      const bool patchable = step == 1 && word >= hcq::grid_x_dword &&
                             word <= hcq::grid_z_dword;
      if (!patchable)
        require(ib[absolute] == materialized[absolute],
                "HCQ grid patch mutated a non-patch PM4 dword");
    }
  image.patch_completion(ib, 77);
  const size_t last = image.packet_offset(steps.size() - 1);
  require(ib[last + hcq::signal_value_dword] == 77,
          "HCQ completion value patch mismatch");
  require(ib[image.packet_offset(0) + hcq::dispatch_dwords] ==
              abi::packet3(0x46, 1),
          "HCQ completion patch mutated an intermediate execution barrier");
  require(image.words() == original && image.hash() == original_hash,
          "dynamic patching mutated the immutable HCQ template");

  bool rejected = false;
  try {
    image.patch_grid(ib, 0, {0, 1, 1});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "HCQ grid patch accepted a zero dimension");
}

void test_kernarg_alignment() {
  auto steps = test_steps();
  // FWHT followed by MIX1 multi-projection. Its by-value descriptor at
  // byte 8 can be addressed using base | 8 by the compiled shader.
  steps[0].kernarg_bytes = 24;
  steps[1].kernarg_bytes = 104;
  steps[1].kernarg_alignment = 8;
  steps[2].kernarg_alignment = 4;
  hcq::TemplateImage image(120001, steps);
  require(image.kernarg_offset(1) == 32 && image.kernarg_offset(2) == 144 &&
              image.kernarg_offset(3) == 192,
          "kernarg packing must respect the HSA minimum and stricter alignments");
}

void test_long_chain() {
  for (size_t n : std::array<size_t, 7>{255, 256, 257, 1358, 1366, 1571, hcq::max_steps}) {
    std::vector<hcq::TemplateStep> steps(n, test_step(0));
    hcq::TemplateImage image(120001, steps);
    require(image.dword_count() == n * 48 + 10, "long chain length");
    require(image.dword_count() <= hcq::max_ib_dwords, "long chain exceeds IB cap");
    std::vector<uint32_t> ib(image.dword_count() + 1, 0xdeadbeef);
    image.materialize(ib, std::vector<uint64_t>(n, steps.front().entry), 4096, 8192);
    auto expected = ib;
    expected[(n - 1) * 48 + hcq::signal_value_dword] = 42;
    image.patch_completion(ib, 42);
    require(expected == ib, "completion crossed packet boundary");
    std::vector<std::byte> args(image.kernarg_bytes());
    std::array<uint64_t, 4> words{1, 2, 3, 4};
    image.patch_arguments(args, n - 1, words);
    require(!std::memcmp(args.data() + args.size() - sizeof(words), words.data(),
                         sizeof(words)), "last argument offset");
    try {
      image.patch_arguments(args, n, words);
      require(false, "accepted out-of-range step");
    } catch (const std::out_of_range &) {}
  }
  for (bool oversized_ib : {true, false}) {
    auto step = test_step(0);
    if (!oversized_ib) step.kernarg_alignment = 4096;
    try {
      hcq::TemplateImage image(120001, std::vector<hcq::TemplateStep>(
          oversized_ib ? hcq::max_steps + 1 : 1358, step));
      require(false, "accepted oversized HCQ allocation");
    } catch (const std::invalid_argument &) {}
  }
}

void test_architecture_templates() {
  const auto steps = test_steps();
  hcq::TemplateImage gfx1151(110501, steps), gfx1201(120001, steps);
  require(gfx1151.dword_count() == gfx1201.dword_count(),
          "per-architecture HCQ templates have different shapes");
  require(gfx1151.hash() != gfx1201.hash(),
          "per-architecture HCQ templates are not distinct");
  bool rejected = false;
  try {
    hcq::TemplateImage invalid(1, steps);
    (void)invalid;
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "unsupported architecture produced an HCQ template");
}
} // namespace

int main() try {
  test_generation_slots();
  test_kernarg_alignment();
  test_long_chain();
  test_template(110501);
  test_template(120001);
  test_architecture_templates();
  std::cout << "P2 HCQ CPU template tests passed\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << "\n";
  return 1;
}
