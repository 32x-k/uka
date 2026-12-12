#include "abi/kfd.hpp"
#include "abi/pm4.hpp"
#include "hsaco.hpp"
#include "native.hpp"
#include "ref/ring.hpp"
#include "submission.hpp"
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
using namespace uka::amd;
namespace {
constexpr abi::ComputeDispatch dispatch_example{
    0x123456789a00, 0xabcd12345678, 0, 1, 4, 0x40, 513, {4, 3, 2}, {64, 2, 1}};

// Compare the whole IB against dwords from the GC 11.5 / 12.0 register tables
// and PM4 definitions, including the shifted program VA and full kernarg VA.
constexpr std::array<uint32_t, 58> gfx1151_dispatch{
    0xc0065800, 0,          0xffffffff, 0xffffffff, 0,          0,
    0,          0xc3f1,     0xc0027600, 0x20c,      0x3456789a, 0x12,
    0xc0027600, 0x212,      0x100001,   0x10004,    0xc0017600, 0x228,
    0x40,       0xc0017600, 0x215,      0,          0xc0037600, 0x21b,
    0,          0,          0,          0xc0067600, 0x204,      0,
    0,          0,          64,         2,          1,          0xc0047600,
    0x240,      0x12345678, 0xabcd,     0,          0,          0xc0031500, 4,          3,
    2,          0x8005,     0xc0004600, 0x407,      0xc0001000, 0,
    0xc0064900, 0x0660f514,
    0x20000000, 0x87654320, 0x1234,     17,         0,          0};
constexpr auto gfx1201_dispatch = [] {
  auto words = gfx1151_dispatch;
  words[7] = 0xc3c1;
  words[14] = 1;
  words[51] = 0x0660c514;
  return words;
}();
static_assert(abi::dispatch_packet(abi::pm4(110501), dispatch_example,
                                   0x123487654320, 17) == gfx1151_dispatch);
static_assert(abi::dispatch_packet(abi::pm4(120001), dispatch_example,
                                   0x123487654320, 17) == gfx1201_dispatch);
constexpr abi::ComputeDispatch dispatch_ptr_example{
    0x123456789a00, 0xabcd12345678, 0xfeedcafe1234, 1, 4, 0x40, 513,
    {4, 3, 2}, {64, 2, 1}};
constexpr auto dispatch_ptr_packet =
    abi::dispatch_packet(abi::pm4(120001), dispatch_ptr_example, 0x123487654320, 17);
static_assert(dispatch_ptr_packet[37] == 0xcafe1234 &&
              dispatch_ptr_packet[38] == 0xfeed &&
              dispatch_ptr_packet[39] == 0x12345678 &&
              dispatch_ptr_packet[40] == 0xabcd);
} // namespace

int main(int argc, char **argv) {
  static_assert(tinygrad_ref::ring_index(9, 8) == 1);
  static_assert(has_ring_space(9, 7, 5, 8));
  static_assert(has_ring_space(17, 15, 5, 8));
  static_assert(!has_ring_space(9, 7, 6, 8));
  static_assert(has_ring_space(1024, 0, 64, 1024));
  static_assert(!has_ring_space(1023, 0, 64, 1024));
  static_assert(ring_tail_padding(13, 6, 16) == 3);
  static_assert(!has_ring_space(13, 2, 6, 16));
  static_assert(has_ring_space(13, 10, 6, 16));
  static_assert(abi::pm4(110501).release_event !=
                abi::pm4(120001).release_event);
  FenceSlots<2> slots;
  if (slots.reserve(1, 0) != 0 || slots.reserve(2, 0) != 1 ||
      slots.reserve(3, 0) || slots.reserve(3, 1) != 0)
    return 1;
  Recorder r;
  for (unsigned i = 0; i < 300; ++i)
    r.add(1, 120001, 2, Action::submit, 0, i, 0);
  auto records = r.snapshot();
  if (records.size() != 256 || records.front().sequence != 45 ||
      records.back().value != 299)
    return 1;
  r.add(1, 110501, 2, Action::dispatch, dispatch_example.entry, 17, 16,
        {dispatch_example.kernarg, 0x123487654320, dispatch_example.groups,
         dispatch_example.threads});
  const auto launch = r.snapshot().back();
  if (launch.address != dispatch_example.entry || launch.value != 17 ||
      launch.completed != 16 ||
      launch.dispatch.kernarg != dispatch_example.kernarg ||
      launch.dispatch.fence_address != 0x123487654320 ||
      launch.dispatch.groups != dispatch_example.groups ||
      launch.dispatch.threads != dispatch_example.threads)
    return 1;
  // Optional rows from the P0.5 kernel inventory: path target name accepted
  // descriptor.
  if (argc == 2) {
    std::ifstream cases(argv[1]);
    std::string path, target, name;
    bool accepted;
    uint64_t descriptor;
    unsigned count = 0, failures = 0;
    while (cases >> path >> target >> name >> accepted >> descriptor) {
      std::ifstream f(path, std::ios::binary);
      if (!f)
        return 2;
      std::vector<char> data(std::istreambuf_iterator<char>(f), {});
      bool loaded = false;
      try {
        auto image = load_hsaco(std::as_bytes(std::span(data)), target, name);
        loaded = true;
        if (image.descriptor != descriptor)
          return 1;
      } catch (const std::exception &) {
      }
      if (loaded != accepted) {
        std::cerr << path << " " << name << " expected " << accepted << "\n";
        ++failures;
      }
      ++count;
    }
    std::cout << count << " inventory cases, " << failures << " mismatches\n";
    return count && cases.eof() && !failures ? 0 : 1;
  }
  return argc == 1 ? 0 : 2;
}
