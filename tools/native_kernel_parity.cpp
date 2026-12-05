#include "kernel_parity_fixture.hpp"
#include "native.hpp"
#include <iomanip>
#include <iostream>
#include <openssl/sha.h>

namespace {
constexpr std::array<uint32_t, 3> groups{parity::groups, 1, 1},
    threads{parity::threads, 1, 1};

std::filesystem::path find_node(uint32_t target) {
  std::filesystem::path found;
  for (const auto &node : std::filesystem::directory_iterator(
           "/sys/class/kfd/kfd/topology/nodes")) {
    std::ifstream props(node.path() / "properties");
    std::string key;
    uint64_t value;
    while (props >> key >> value)
      if (key == "gfx_target_version" && value == target) {
        if (!found.empty())
          throw std::runtime_error("multiple KFD nodes for architecture");
        found = node.path();
      }
  }
  if (found.empty())
    throw std::runtime_error("requested KFD architecture unavailable");
  return found;
}

void dump(uka::amd::Recorder &history) {
  for (const auto &record : history.snapshot()) {
    std::cerr << record.sequence << " gpu=" << record.gpu
              << " gfx=" << record.arch << " queue=" << record.queue
              << " action=" << int(record.action)
              << " address=" << record.address << " value=" << record.value
              << " completed=" << record.completed << " ns=" << record.nanos;
    if (record.action == uka::amd::Action::dispatch) {
      const auto &d = record.dispatch;
      std::cerr << " kernarg=" << d.kernarg << " fence=" << d.fence_address
                << " grid=" << d.groups[0] << "," << d.groups[1] << ","
                << d.groups[2] << " block=" << d.threads[0] << ","
                << d.threads[1] << "," << d.threads[2];
    }
    std::cerr << "\n";
  }
}
} // namespace

int main(int argc, char **argv) try {
  const bool check_only =
      argc == 4 && std::string_view(argv[1]) == "--check-hsaco";
  if (argc != 4) {
    std::cerr << "Usage: uka-native-kernel-parity ARCH HSACO OUTPUT\n"
                 "       uka-native-kernel-parity --check-hsaco ARCH HSACO\n";
    return 2;
  }
  std::string_view arch = argv[check_only ? 2 : 1];
  auto target = parity::target(arch);
  auto image = uka::amd::load_hsaco(parity::read(argv[check_only ? 3 : 2]),
                                    arch, parity::kernel);
  uka::amd::validate_dispatch(image, 3, groups, threads);
  if (check_only) {
    std::cout << arch << " COV5 descriptor=" << image.descriptor
              << " entry=" << image.entry << " kernarg=" << image.kernarg_size
              << "\n";
    return 0;
  }

  parity::Inputs input;
  parity::Data output{};
  std::array<uka::amd::DispatchBuffer, 3> buffers{{
      {std::as_bytes(std::span(input.a)), {}, true},
      {std::as_bytes(std::span(input.b)), {}, false},
      {{}, std::as_writable_bytes(std::span(output)), false},
  }};
  uka::amd::Recorder history;
  try {
    uka::amd::dispatch(find_node(target), history, image, buffers, groups,
                       threads);
  } catch (...) {
    dump(history);
    throw;
  }
  dump(history);
  std::ofstream file(argv[3], std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  const auto *bytes = reinterpret_cast<const unsigned char *>(output.data());
  file.write(reinterpret_cast<const char *>(bytes), sizeof(output));
  file.close();
  std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
  if (!SHA256(bytes, sizeof(output), digest.data()))
    throw std::runtime_error("SHA-256 failed");
  std::cout << "SHA-256 " << std::hex << std::setfill('0');
  for (auto byte : digest)
    std::cout << std::setw(2) << unsigned(byte);
  std::cout << "  " << argv[3] << "\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << "\n";
  return 1;
}
