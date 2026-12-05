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
int main(int argc, char **argv) {
  static_assert(tinygrad_ref::ring_index(9, 8) == 1);
  static_assert(has_ring_space(9, 7, 5, 8));
  static_assert(!has_ring_space(9, 7, 6, 8));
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
