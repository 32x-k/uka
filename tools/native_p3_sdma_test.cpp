#include "abi/pm4.hpp"
#include "native.hpp"
#include "sdma_submission.hpp"
#include <iostream>

namespace {
using namespace uka::amd;
using namespace uka::amd::abi;

constexpr uint64_t source = 0x123456789abcde00;
constexpr uint64_t destination = 0x0123456789abcf00;
constexpr uint64_t fence_address = 0x23456789abcdef00;
static_assert(sdma::linear_copy(source, destination, 1) ==
              std::array{1u, 0u, 0u, 0x9abcde00u, 0x12345678u, 0x89abcf00u,
                         0x01234567u});
static_assert(sdma::linear_copy(source, destination, sdma::max_copy_bytes)[1] ==
              0x3fffffffu);
static_assert(sdma::fence(fence_address, 7) ==
              std::array{0x00030005u, 0xabcdef00u, 0x23456789u, 7u});
static_assert(sdma::atomic_add64(fence_address, source) ==
              std::array{0x5e00000au, 0xabcdef00u, 0x23456789u, 0x9abcde00u,
                         0x12345678u, 0u, 0u, 0u});
static_assert(sdma::timestamp(fence_address) ==
              std::array{0x20du, 0xabcdef00u, 0x23456789u});
static_assert(sdma::poll_memory(fence_address, 7) ==
              std::array{0xd0000008u, 0xabcdef00u, 0x23456789u, 7u, 0xffffffffu,
                         0x0fff0004u});
static_assert(sdma::user_gcr(true) ==
              std::array{0x111u, 0u, 0xc3c00000u, 0u, 0u});
static_assert(sdma::user_gcr(false) ==
              std::array{0x111u, 0u, 0x80400000u, 0u, 0u});
static_assert(sdma::poll_register(0x1234, 4, 0xf) ==
              std::array{0x30000008u, 0x48d0u, 0u, 4u, 0xfu, 0x0fff000au});
static_assert(sdma::nop() == 0 && sdma::nop(8) == 0x00070000);
static_assert(wait_memory_packet(fence_address, 7) ==
              std::array{0xc0053c00u, 0x15u, 0xabcdef00u, 0x23456789u, 7u,
                         0xffffffffu, 4u});
// GPU clock write: the completion-fence packet with DATA_SEL(3), so the only
// difference from signal_packet() is the payload selector and the write can
// only land in the caller's own buffer.
static_assert(clock_release_packet(pm4(120001), fence_address) ==
              std::array{0xc0001000u, 0u, 0xc0064900u,
                         pm4(120001).release_event, 0x60000000u, 0xabcdef00u,
                         0x23456789u, 0u, 0u, 0u});
static_assert(clock_release_packet(pm4(120001), fence_address)[4] == 3u << 29);

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <class Function> void rejects(Function call) {
  try {
    call();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("expected invalid SDMA input to be rejected");
}

void test_ring() {
  constexpr uint32_t capacity = 16;
  auto straight = plan_sdma_publication(128, 124, 7, capacity);
  require(straight && straight->start == 0 && straight->padding == 0 &&
              straight->next_bytes == 156,
          "SDMA pointers must use cumulative bytes");
  auto exact = plan_sdma_publication(164, 164, 7, capacity);
  require(exact && exact->start == 9 && exact->padding == 0 &&
              exact->next_bytes == 192,
          "SDMA command ending at ring boundary must not add padding");
  require(!plan_sdma_publication(184, 152, 7, capacity),
          "tail padding must account for unread commands");
  auto wrapped = plan_sdma_publication(184, 160, 7, capacity);
  require(wrapped && wrapped->start == 14 && wrapped->padding == 2 &&
              wrapped->next_bytes == 220,
          "SDMA commands must restart contiguously after wrap");
  std::array<uint32_t, capacity> ring;
  ring.fill(UINT32_MAX);
  const auto packet = sdma::linear_copy(source, destination, 16);
  write_sdma_ring(ring, packet, *wrapped);
  require(std::ranges::equal(std::span(ring).first(7), packet) &&
              ring[7] == UINT32_MAX && ring[13] == UINT32_MAX &&
              ring[14] == sdma::nop() && ring[15] == sdma::nop(),
          "SDMA publication must zero only the tail and write the full packet");
  auto modulo = plan_sdma_publication(184, 32, 7, capacity);
  require(modulo && modulo->next_bytes == wrapped->next_bytes,
          "SDMA backpressure must work with modulo RPTR");
  require(!plan_sdma_publication(1, 0, 7, capacity) &&
              !plan_sdma_publication(0, 2, 7, capacity) &&
              !plan_sdma_publication(0, 0, 0, capacity) &&
              !plan_sdma_publication(0, 0, 9, capacity),
          "SDMA ring must reject unaligned pointers and invalid batch sizes");
}

void test_dependencies() {
  constexpr uint64_t dma_a = fence_address + 256;
  constexpr uint64_t dma_b = dma_a + 256;
  constexpr uint32_t produced = 7, sent = 4, received = 12;
  const auto a = sdma_copy_commands(source, destination, 16, dma_a, sent,
                                    fence_address, produced);
  const auto b =
      sdma_copy_commands(destination, source, 16, dma_b, received, dma_a, sent);
  const auto consumer = wait_memory_packet(dma_b, received);
  require(a.size() == 33 && b.size() == 33, "unexpected SDMA submission size");
  require(
      std::ranges::equal(std::span(a).first(6),
                         sdma::poll_memory(fence_address, produced)) &&
          std::ranges::equal(std::span(a).subspan(6, 6), sdma::hdp_flush()) &&
          std::ranges::equal(std::span(a).subspan(12, 5), sdma::user_gcr(true)) &&
          std::ranges::equal(std::span(a).subspan(17, 7),
                             sdma::linear_copy(source, destination, 16)) &&
          std::ranges::equal(std::span(a).subspan(24, 5), sdma::user_gcr(false)) &&
          std::ranges::equal(std::span(a).last(4), sdma::fence(dma_a, sent)),
      "producer wait, cache acquire, copy, cache release and fence ordering");

  const auto producer = signal_packet(pm4(120001), fence_address, produced);
  require(a[1] == producer[5] && a[2] == producer[6] && a[3] == producer[7],
          "SDMA wait must target the published compute timeline");
  require(b[1] == a[30] && b[2] == a[31] && b[3] == a[32],
          "the receiving SDMA queue must target the sending timeline");
  require(consumer[2] == b[30] && consumer[3] == b[31] && consumer[4] == b[32],
          "the consuming compute queue must target the destination timeline");
  require(((b[0] >> 28) & 7u) == 5 && (consumer[1] & 7u) == 5,
          "waits must accept later timeline generations");
  const auto standalone =
      sdma_copy_commands(source, destination, 16, dma_a, sent);
  require(standalone.size() == 27 && standalone.front() == sdma::hdp_flush()[0],
          "standalone copy must omit the dependency poll");
  const auto split = sdma_copy_commands(
      source, destination, size_t(sdma::max_copy_bytes) + 1, dma_a, sent);
  require(split.size() == 34 && split[12] == sdma::max_copy_bytes - 1 &&
              split[19] == 0 &&
              split[21] == uint32_t(source + sdma::max_copy_bytes) &&
              split[23] == uint32_t(destination + sdma::max_copy_bytes),
          "large copy must split with consecutive ranges");
}

void test_invalid_inputs() {
  rejects([] { sdma::linear_copy(source, destination, 0); });
  rejects(
      [] { sdma::linear_copy(source, destination, sdma::max_copy_bytes + 1); });
  rejects([] { sdma::fence(fence_address + 1, 1); });
  rejects([] { sdma::atomic_add64(fence_address + 4, 1); });
  rejects([] { sdma::timestamp(fence_address + 4); });
  rejects([] { sdma::nop(0); });
  rejects([] { sdma::nop((1u << 14) + 1); });
  rejects([] { sdma::poll_register(UINT32_MAX, 0, 0); });
  rejects([] { sdma::poll_memory(fence_address + 1, 1); });
  rejects([] { sdma_copy_commands(source, destination, 1, fence_address, 0); });
  rejects([] {
    sdma_copy_commands(source, destination, 1, fence_address, 1, source, 0);
  });
  rejects(
      [] { sdma_copy_commands(UINT64_MAX, destination, 2, fence_address, 1); });
  require(NativeFence{}.value() == 0, "default fence must mean no dependency");
}
} // namespace

int main() {
  try {
    test_ring();
    test_dependencies();
    test_invalid_inputs();
    std::cout << "P3 SDMA CPU tests passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
