#include "kernel_parity_fixture.hpp"
#include "native.hpp"
#include "p3_sdma_bench_common.hpp"

namespace {
using namespace uka::amd;
constexpr std::array<uint32_t, 3> groups{p3work::groups, 1, 1};
constexpr std::array<uint32_t, 3> threads{p3work::threads, 1, 1};

KernelImage load(const std::filesystem::path &directory,
                 std::string_view arch) {
  auto image =
      load_hsaco(parity::read(directory / (std::string(arch) + ".hsaco")), arch,
                 "p3_sdma_transform");
  validate_dispatch(image, 2, groups, threads);
  return image;
}

std::span<uint32_t> words(NativeAllocation &allocation) {
  return {reinterpret_cast<uint32_t *>(allocation.cpu().data()), p3work::words};
}

void self_test() {
  std::array<uint32_t, p3work::words> input{}, output{};
  p3work::initialize(input, 0);
  const auto digest = p2work::sha256_hex(p3work::expected(input, false));
  if (digest !=
      "5ab7f83cdaac99b687eec197fa7bc3884abf1ad29a46cbe88a00100c4a9707a2")
    throw std::runtime_error("P3 CPU reference SHA-256 mismatch: " + digest);
  for (bool host_only : {false, true})
    p3work::measure(
        host_only ? "host" : "compute", 2, input, output, host_only, [&] {
          for (uint32_t i = 0; i < output.size(); ++i) {
            const auto first = p3work::transform(input[i], i);
            output[i] = host_only ? first : p3work::transform(first, i);
          }
        });
  std::cout << "result=pass\n";
}

void large_copy_probe(NativeDevice &source, NativeDevice &destination,
                      NativeSdmaQueue &send) {
  for (size_t bytes : {size_t(16) << 10, size_t(64) << 20}) {
    auto input = source.allocate_shared_gtt(bytes, destination);
    auto device_copy = source.allocate(bytes, MemoryDomain::visible_vram);
    auto output = source.allocate_shared_gtt(bytes, destination);
    auto *in = reinterpret_cast<uint32_t *>(input.cpu().data());
    auto *out = reinterpret_cast<uint32_t *>(output.cpu().data());
    const size_t words_n = bytes / sizeof(uint32_t);
    for (unsigned iteration = 0; iteration < 8; ++iteration) {
      for (size_t i = 0; i < words_n; ++i) {
        in[i] = uint32_t((i + iteration) * 0x9e3779b9u) ^ uint32_t(i >> 7);
        out[i] = 0xa5a5a5a5u;
      }
      const auto h2d = send.copy(input, device_copy, bytes);
      send.wait(send.copy(device_copy, output, bytes, h2d));
      for (size_t i = 0; i < words_n; ++i) {
        const uint32_t expected =
            uint32_t((i + iteration) * 0x9e3779b9u) ^ uint32_t(i >> 7);
        if (out[i] != expected)
          throw std::runtime_error("large SDMA copy mismatch bytes=" +
                                   std::to_string(bytes) + " iteration=" +
                                   std::to_string(iteration) + " word=" +
                                   std::to_string(i));
      }
    }
    std::cout << "shared_large_copy_bytes_" << bytes << "=pass\n";
  }
}

void large_dependency_probe(NativeDevice &source, NativeDevice &destination,
                            NativeSdmaQueue &send, NativeQueue &producer,
                            const KernelImage &image) {
  constexpr size_t bytes = size_t(64) << 20;
  constexpr size_t tail = p3work::bytes;
  auto input = source.allocate_shared_gtt(bytes, destination);
  auto device_copy = source.allocate(bytes, MemoryDomain::visible_vram);
  auto output = source.allocate(tail, MemoryDomain::visible_vram);
  auto *in = reinterpret_cast<uint32_t *>(input.cpu().data());
  auto *out = reinterpret_cast<uint32_t *>(output.cpu().data());
  constexpr size_t words_n = tail / sizeof(uint32_t);
  const uint64_t tail_va = device_copy.va() + bytes - tail;
  const std::array args{tail_va, output.va()};
  for (unsigned iteration = 0; iteration < 8; ++iteration) {
    const size_t tail_word = (bytes - tail) / sizeof(uint32_t);
    for (size_t i = 0; i < bytes / sizeof(uint32_t); ++i)
      in[i] = uint32_t((i + iteration) * 0x85ebca6bu) ^ 0x1234abcd;
    for (size_t i = 0; i < words_n; ++i)
      out[i] = ~p3work::transform(in[tail_word + i], uint32_t(i));
    const auto copied = send.copy(input, device_copy, bytes);
    producer.wait(producer.submit_after(copied, image, args, groups, threads));
    for (size_t i = 0; i < words_n; ++i) {
      const uint32_t expected =
          p3work::transform(in[tail_word + i], uint32_t(i));
      if (out[i] != expected)
        throw std::runtime_error("large H2D dependency mismatch iteration=" +
                                 std::to_string(iteration) + " word=" +
                                 std::to_string(i));
    }
  }
  std::cout << "shared_large_h2d_compute_dependency=pass\n";
}

void interior_dependency_probe(NativeDevice &source, NativeDevice &destination,
                               NativeSdmaQueue &send, NativeQueue &producer,
                               const KernelImage &image) {
  constexpr size_t arena_bytes = 64 << 10;
  constexpr size_t src_offset = 0x45c0;
  auto arena = source.allocate_shared_gtt(arena_bytes, destination);
  auto device_copy = source.allocate(p3work::bytes, MemoryDomain::visible_vram);
  auto output = source.allocate(p3work::bytes, MemoryDomain::visible_vram);
  auto *in = reinterpret_cast<uint32_t *>(
      static_cast<std::byte *>(arena.cpu().data()) + src_offset);
  auto *out = reinterpret_cast<uint32_t *>(output.cpu().data());
  const std::array args{device_copy.va(), output.va()};
  for (unsigned iteration = 0; iteration < 32; ++iteration) {
    for (uint32_t i = 0; i < p3work::words; ++i)
      in[i] = (i + iteration) * 0x85ebca6bu ^ 0x1234abcd;
    for (uint32_t i = 0; i < p3work::words; ++i)
      out[i] = ~p3work::transform(in[i], i);
    const auto copied = send.copy(arena, src_offset, device_copy, 0,
                                  p3work::bytes, uka::amd::NativeFence{});
    producer.wait(producer.submit_after(copied, image, args, groups, threads));
    for (uint32_t i = 0; i < p3work::words; ++i) {
      const uint32_t expected = p3work::transform(in[i], i);
      if (out[i] != expected)
        throw std::runtime_error("interior H2D dependency mismatch iteration=" +
                                 std::to_string(iteration) + " word=" +
                                 std::to_string(i));
    }
  }
  std::cout << "shared_interior_h2d_compute_dependency=pass\n";
}

void benchmark(std::string_view source_arch, std::string_view destination_arch,
               const std::filesystem::path &directory, unsigned count,
               Recorder &history) {
  const bool cross = source_arch != destination_arch;
  const auto source_image = load(directory, source_arch);
  const auto destination_image =
      cross ? load(directory, destination_arch) : source_image;
  NativeDevice source(find_native_node(p3work::architecture(source_arch)),
                      history);
  std::optional<NativeDevice> peer;
  if (cross)
    peer.emplace(find_native_node(p3work::architecture(destination_arch)),
                 history, source);
  auto &destination = cross ? *peer : source;

  auto input = source.allocate(p3work::bytes, MemoryDomain::gtt);
  auto produced = source.allocate(p3work::bytes, MemoryDomain::vram);
  auto copied = destination.allocate(p3work::bytes, MemoryDomain::vram);
  auto output = destination.allocate(p3work::bytes, MemoryDomain::gtt);
  std::optional<NativeAllocation> staging;
  if (cross)
    staging.emplace(source.allocate_shared_gtt(p3work::bytes, destination));

  NativeQueue producer(source);
  std::optional<NativeQueue> peer_compute;
  if (cross)
    peer_compute.emplace(destination);
  auto &consumer = cross ? *peer_compute : producer;
  NativeSdmaQueue send(source, cross ? &destination : nullptr, 1024);
  std::optional<NativeSdmaQueue> receive;
  if (cross)
    receive.emplace(destination, nullptr, 1024);

  const std::array produce{input.va(), produced.va()};
  const std::array consume{copied.va(), output.va()};
  auto produced_fence = [&] {
    return producer.published_fence(
        producer.submit(source_image, produce, groups, threads));
  };

  std::cout << "path=" << (cross ? "shared-gtt" : "local") << '\n';
  p3work::measure("compute", count, words(input), words(output), false, [&] {
    const auto sent = send.copy(produced, cross ? *staging : copied,
                                p3work::bytes, produced_fence());
    const auto copied_fence =
        cross ? receive->copy(*staging, copied, p3work::bytes, sent) : sent;
    consumer.wait(consumer.submit_after(copied_fence, destination_image,
                                        consume, groups, threads));
  });
  if (!cross) {
    p3work::measure("host", count, words(input), words(output), true, [&] {
      send.wait(send.copy(produced, output, p3work::bytes, produced_fence()));
    });
    const std::array h2d_compute{produced.va(), copied.va()};
    p3work::measure("h2d_compute", count, words(input), words(output), true, [&] {
      const auto h2d = send.copy(input, produced, p3work::bytes);
      const auto kernel = producer.published_fence(
          producer.submit_after(h2d, source_image, h2d_compute, groups, threads));
      send.wait(send.copy(copied, output, p3work::bytes, kernel));
    });
  }
  if (cross) {
    large_copy_probe(source, destination, send);
    large_dependency_probe(source, destination, send, producer, source_image);
    interior_dependency_probe(source, destination, send, producer, source_image);
  }
  std::cout << "result=pass\n";
}
} // namespace

int main(int argc, char **argv) {
  Recorder history;
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
      self_test();
    } else if (argc == 3 && std::string_view(argv[1]) == "--check-hsaco") {
      load(argv[2], "gfx1201");
      load(argv[2], "gfx1151");
      std::cout << "result=pass\n";
    } else if (argc == 4 || argc == 5) {
      benchmark(argv[1], argv[2], argv[3],
                argc == 5 ? p3work::iterations(argv[4]) : 256, history);
    } else {
      throw std::invalid_argument("usage: uka-native-p3-sdma-bench SRC_ARCH "
                                  "DST_ARCH HSACO_DIR [ITERATIONS]");
    }
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    if (history.total())
      std::cerr << crash_bundle(history, {});
    return 1;
  }
}
