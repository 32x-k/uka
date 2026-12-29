// MIX1 v1 container, MAD trellis (mix.mad1 / mix.madg), and 16x128 iqr_tile
// layout specification based on MistVVK/llm-weight-tools (0BSD).

#include "test_fixture.hpp"
#include "uka/mix_ref_decode.hpp"
#include "uka/mix_tile_repack.hpp"
#include "uka/mix_wave32.hpp"
#include "uka/mix_matrix.hpp"
#include "native.hpp"

#include <hip/hip_runtime_api.h>

#include <cmath>
#include <cstring>
#include <functional>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <type_traits>
#include <utility>

namespace {

using namespace uka::mix;
using namespace uka::mix::test;
namespace amd = uka::amd;

constexpr unsigned wave = 32;
constexpr unsigned waves_per_block = MIX_WAVE32_WORKGROUP / wave;
constexpr std::array<uint32_t, 3> threads{wave * waves_per_block, 1, 1};
constexpr unsigned max_batch = RoutedGroup::width;
using Grid = std::array<uint32_t, 3>;

unsigned ceil_div(size_t n, unsigned d) {
    const size_t result = n / d + (n % d != 0);
    check(result <= std::numeric_limits<unsigned>::max(), "grid does not fit uint32");
    return unsigned(result);
}

template<class T>
Bytes bytes_of(const std::vector<T>& data) {
    return {reinterpret_cast<const uint8_t*>(data.data()), data.size() * sizeof(T)};
}

void hip_check(hipError_t code) { check(code == hipSuccess, hipGetErrorString(code)); }

struct HipBuffer {
    void* ptr = nullptr;
    explicit HipBuffer(size_t bytes) { hip_check(hipMalloc(&ptr, bytes)); }
    ~HipBuffer() { if (ptr) (void)hipFree(ptr); }
    HipBuffer(const HipBuffer&) = delete;
    HipBuffer(HipBuffer&& other) noexcept : ptr(std::exchange(other.ptr, nullptr)) {}
    uint64_t va() const { return reinterpret_cast<uintptr_t>(ptr); }
    void write(Bytes data) const { hip_check(hipMemcpy(ptr, data.data(), data.size(), hipMemcpyHostToDevice)); }
    void read(std::span<float> data) const {
        hip_check(hipMemcpy(data.data(), ptr, data.size_bytes(), hipMemcpyDeviceToHost));
    }
};

struct HipDevice {
    hipStream_t stream{};
    hipModule_t module{};
    explicit HipDevice(const char* path) {
        hip_check(hipModuleLoad(&module, path));
        const auto result = hipStreamCreate(&stream);
        if (result != hipSuccess)
            (void)hipModuleUnload(module);
        hip_check(result);
    }
    ~HipDevice() {
        (void)hipStreamDestroy(stream);
        (void)hipModuleUnload(module);
    }
    HipBuffer allocate(size_t bytes) { return HipBuffer(bytes); }
    hipFunction_t kernel(const std::string& name) const {
        hipFunction_t result{};
        hip_check(hipModuleGetFunction(&result, module, name.c_str()));
        return result;
    }
    void launch(hipFunction_t kernel, std::span<const std::byte> args, Grid grid) const {
        size_t size = args.size_bytes();
        void* config[]{HIP_LAUNCH_PARAM_BUFFER_POINTER, const_cast<std::byte*>(args.data()),
                       HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
        hip_check(hipModuleLaunchKernel(kernel, grid[0], grid[1], grid[2],
                                       threads[0], threads[1], threads[2], 0, stream, nullptr, config));
    }
    void sync() const { hip_check(hipStreamSynchronize(stream)); }
};

struct NativeBuffer {
    amd::NativeAllocation mem;
    uint64_t va() const { return mem.va(); }
    void write(Bytes data) { std::memcpy(mem.cpu().data(), data.data(), data.size()); }
    void read(std::span<float> data) { std::memcpy(data.data(), mem.cpu().data(), data.size_bytes()); }
};

struct NativeDevice {
    amd::Recorder recorder;
    amd::NativeDevice device{amd::find_native_node(120001), recorder};
    amd::NativeQueue queue{device};
    Buffer image;
    explicit NativeDevice(const char* path) {
        std::ifstream file(path, std::ios::binary);
        check(bool(file), "open HSACO");
        image.assign(std::istreambuf_iterator<char>(file), {});
    }
    NativeBuffer allocate(size_t bytes) { return {device.allocate(bytes, amd::MemoryDomain::visible_vram)}; }
    amd::KernelImage kernel(const std::string& name) const {
        return amd::load_hsaco(std::as_bytes(std::span(image)), "gfx1201", name);
    }
    void launch(const amd::KernelImage& kernel, std::span<const std::byte> args, Grid grid) {
        queue.submit_bytes(kernel, args, grid, threads);
    }
    void sync() { queue.wait_idle(); }
};

template<class Device>
auto upload(Device& device, Bytes data) {
    auto storage = device.allocate(std::max<size_t>(data.size(), 1));
    if (!data.empty())
        storage.write(data);
    return storage;
}

std::vector<float> activations(size_t count) {
    std::vector<float> result(count);
    for (size_t i = 0; i < count; ++i)
        result[i] = float(int32_t(scramble(uint32_t(i + 123))) >> 8) * 0x1.000002p-23f;
    return result;
}

void exact(std::span<const float> a, std::span<const float> b, std::string_view label) {
    check(a.size() == b.size(), std::string(label) + " size");
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
            std::ostringstream detail;
            detail << label << " at " << i << " GPU=" << std::hexfloat << a[i] << " CPU=" << b[i];
            throw std::runtime_error(detail.str());
        }
    }
}

void self_test() {
    constexpr std::array good{1.0f, -0.0f, 3.0f};
    exact(good, good, "valid");
    const auto rejects = [&](std::span<const float> got, std::span<const float> expected) {
        try {
            exact(got, expected, "fault injection");
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("parity checker accepted altered output");
    };
    rejects(std::span(good).first<2>(), good);
    rejects(std::array{1.0f, 0.0f, 3.0f}, good);
    const std::array nan{std::numeric_limits<float>::quiet_NaN()};
    rejects(nan, nan);
}

struct Error {
    double abs = 0, rel = 0;
    void add(double actual, double expected) {
        const double delta = std::abs(actual - expected);
        abs = std::max(abs, delta);
        if (expected != 0)
            rel = std::max(rel, delta / std::abs(expected));
    }
};

std::vector<float> fwht_f32(std::vector<float> x) {
    for (size_t block = 0; block < x.size(); block += BLOCK_K) {
        for (size_t d = 1; d < BLOCK_K; d *= 2) {
            for (size_t pair = 0; pair < BLOCK_K; pair += 2 * d) {
                for (size_t i = block + pair; i < block + pair + d; ++i) {
                    const float a = x[i], b = x[i + d];
                    x[i] = a + b;
                    x[i + d] = a - b;
                }
            }
        }
    }
    return x;
}

template<class Device>
auto rotate(Device& device, const std::vector<float>& input, bool report = false) {
    auto x = upload(device, bytes_of(input));
    auto rotated = device.allocate(input.size() * sizeof(float));
    const auto kernel = device.kernel("fwht128_wave32");
    const size_t blocks = input.size() / BLOCK_K;
    const Fwht128Wave32::packet_type args(reinterpret_cast<const float*>(x.va()),
                                        reinterpret_cast<float*>(rotated.va()), blocks);
    device.launch(kernel, args.bytes(), {ceil_div(blocks, waves_per_block), 1, 1});
    device.sync();
    std::vector<float> result(input.size());
    rotated.read(result);
    exact(result, fwht_f32(input), "FWHT stage parity");
    if (report) {
        Error error;
        for (size_t i = 0; i < blocks; ++i) {
            std::array<double, BLOCK_K> reference;
            std::copy_n(input.begin() + i * BLOCK_K, BLOCK_K, reference.begin());
            fwht128(reference);
            for (size_t c = 0; c < BLOCK_K; ++c)
                error.add(result[i * BLOCK_K + c], reference[c]);
        }
        std::cout << "T1 " << blocks << " blocks: max abs=" << error.abs << " max rel=" << error.rel << '\n';
    }
    return rotated;
}

struct Weights {
    Bytes codes, scales, columns;
    unsigned rows, cols, bits, state, run;
    bool bf16;

    std::string kernel() const {
        return bits == 8 ? "mix_i8_g128_gemv_wave32" : "mix_mad1_iqr_gemv_wave32_u" + std::to_string(bits);
    }
    unsigned groups() const { return cols / BLOCK_K; }
    unsigned grid_width() const { return ceil_div(rows, waves_per_block * (bits == 8 ? 1 : IQR_TILE_ROWS)); }
};

Weights weights(const MixReader& reader, const MixEntry& entry) {
    const auto& enc = reader.encoding(entry.index);
    const bool i8 = std::string_view(enc.scheme) == "i8";
    const unsigned scale = i8 ? 1 : 2;
    check(entry.rows <= UINT32_MAX && entry.cols <= UINT32_MAX, "matrix exceeds kernel dimensions");
    return {reader.plane_span(entry.index, 0), reader.plane_span(entry.index, scale),
            enc.n_planes == 4 ? reader.plane_span(entry.index, 3) : Bytes{},
            unsigned(entry.rows), unsigned(entry.cols), dtype_bits(DType(enc.planes[0].dtype)),
            i8 ? 0u : unsigned(enc.planes[1].block[1]), i8 ? 0u : unsigned(enc.planes[1].block[0]),
            DType(enc.planes[scale].dtype) == DType::bf16};
}

template<class Device>
class Matmul {
    using Storage = decltype(std::declval<Device&>().allocate(0));
    using Kernel = decltype(std::declval<Device&>().kernel(""));
    Device& device;
    Weights w;
    Kernel kernel;
    std::optional<Kernel> batch_kernel;
    Storage codes, scales, columns;

    static Storage upload_codes(Device& device, const Weights& w) {
        if (w.bits == 8)
            return upload(device, w.codes);
        const auto tile = repack_mad1_to_iqr_tile(w.codes, w.rows, w.cols, w.bits, 4);
        check(reinterpret_cast<uintptr_t>(tile.bytes().data()) % IQR_TILE_ALIGNMENT == 0, "host tile alignment");
        return upload(device, tile.bytes());
    }
public:
    Matmul(Device& device, Weights w)
        : device(device), w(w), kernel(device.kernel(w.kernel())), codes(upload_codes(device, w)),
          scales(upload(device, w.scales)), columns(upload(device, w.columns)) {
        if (w.bits != 8)
            batch_kernel.emplace(device.kernel("mix_mad1_iqr_gemv_wave32_batch_u" + std::to_string(w.bits)));
        check(codes.va() % IQR_TILE_ALIGNMENT == 0, "device code alignment");
    }
    void verify_grouped(uint64_t x, std::span<const float> singles, const QuantDecode& decoded) {
        Matrix matrix{reinterpret_cast<const uint8_t*>(codes.va()),
                      w.bf16 ? nullptr : reinterpret_cast<const float*>(scales.va()),
                      w.bf16 ? reinterpret_cast<const uint16_t*>(scales.va()) : nullptr,
                      w.columns.empty() ? nullptr : reinterpret_cast<const float*>(columns.va()),
                      w.bits, unsigned(w.run / IQR_TILE_ROWS), (1u << w.state) - 1, 1};
        auto experts = upload(device, bytes_of(std::vector<Expert>{{matrix, matrix}}));
        if (w.bits == 6 && w.state == 12 && matrix.row_scale && !matrix.col_scale) {
            using Project = uka::backend::StaticKernelSpec<const Expert*, const int32_t*, const float*, float*,
                                                           unsigned, unsigned, unsigned, unsigned, bool>;
            // Include both one-hot windows and a full reduction across K.
            constexpr unsigned pairs = 5;
            auto ids = upload(device, bytes_of(std::vector<int32_t>(pairs, 0)));
            std::vector<float> got(pairs * w.rows, std::numeric_limits<float>::quiet_NaN());
            auto y = upload(device, bytes_of(got));
            const Project::packet_type args(reinterpret_cast<const Expert*>(experts.va()),
                reinterpret_cast<const int32_t*>(ids.va()), reinterpret_cast<const float*>(x),
                reinterpret_cast<float*>(y.va()), w.rows, w.cols / BLOCK_K, 1u, 1u, false);
            device.launch(device.kernel("mix_routed_project"), args.bytes(), {ceil_div(w.rows, 8), pairs, 1});
            device.sync();
            y.read(got);
            exact(got, singles.first(got.size()), "6-bit routed projection");
        }
        auto verify = [&]<class Group>(bool fast) {
            using Project = uka::backend::StaticKernelSpec<const Expert*, const Group*,
                const unsigned*, const float*, float*, unsigned, unsigned, unsigned, unsigned, bool>;
            const unsigned batch = fast ? WmmaGroup::width : max_batch;
            const unsigned width = fast ? WmmaGroup::width : RoutedGroup::exact_width;
            constexpr unsigned height = 16;
            std::vector<Group> routes;
            // Non-contiguous pair IDs and a partial first group.
            for (unsigned i = 0; i < batch; ++i) {
                if (i == 0 || (i + 1) % width == 0) routes.emplace_back();
                auto& route = routes.back();
                route.pairs[route.count++] = (i * 7) % batch;
            }
            constexpr unsigned max_split = 5;
            auto groups = device.allocate(std::max<size_t>(routes.size(), max_split) * sizeof(Group));
            groups.write(bytes_of(routes));
            auto count = upload(device, bytes_of(std::vector<unsigned>{unsigned(routes.size())}));
            auto input = device.allocate(size_t(batch) * w.cols * sizeof(float));
            std::vector<float> expected(singles.begin(), singles.end());
            if (fast) {
                expected.resize(size_t(batch) * w.rows);
                // With exactly one nonzero K, the WMMA answer must equal
                // the decoded weight rounded to half for every lane.
                std::vector<_Float16> onehot(size_t(batch) * w.cols);
                for (unsigned i = 0; i < batch; ++i) {
                    const unsigned k = (83 * i + 5) % w.cols;
                    onehot[size_t(i) * w.cols + k] = 1;
                    for (unsigned j = 0; j < w.rows; ++j)
                        expected[size_t(i) * w.rows + j] =
                            float(_Float16(decoded.w_rot[size_t(j) * w.cols + k])) + 0.0f;
                }
                input.write(bytes_of(onehot));
            }
            std::vector<float> result(expected.size(), std::numeric_limits<float>::quiet_NaN());
            auto output = upload(device, bytes_of(result));
            const typename Project::packet_type args(reinterpret_cast<const Expert*>(experts.va()),
                reinterpret_cast<const Group*>(groups.va()), reinterpret_cast<const unsigned*>(count.va()),
                reinterpret_cast<const float*>(fast ? input.va() : x),
                reinterpret_cast<float*>(output.va()), w.rows, w.groups(), 8u, 1u, true);
            const auto function = device.kernel(fast ? "mix_prefill_group_wmma" :
                w.bits == 8 ? "mix_prefill_group_i8" : "mix_prefill_group_project");
            auto launch = [&] {
                device.launch(function, args.bytes(), {ceil_div(w.rows, height), unsigned(routes.size()) + 1, 1});
            };
            if constexpr (std::is_same_v<Device, HipDevice>) {
                hipGraph_t graph{};
                hipGraphExec_t exec{};
                hip_check(hipStreamBeginCapture(device.stream, hipStreamCaptureModeThreadLocal));
                launch();
                hip_check(hipStreamEndCapture(device.stream, &graph));
                hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                hip_check(hipGraphLaunch(exec, device.stream));
                device.sync();
                hip_check(hipGraphExecDestroy(exec));
                hip_check(hipGraphDestroy(graph));
            } else {
                launch();
            }
            device.sync();
            output.read(result);
            exact(result, expected, fast ? "group WMMA" : "group exact");
            const bool mad6 = w.bits == 6 && w.state == 12 && matrix.row_scale && !matrix.col_scale;
            if (fast && (mad6 || w.bits == 8)) {
                std::vector<_Float16> dense(size_t(batch) * w.cols);
                for (size_t i = 0; i < dense.size(); ++i)
                    dense[i] = float(int(i * 73 % 127) - 63) / 128.0f;
                input.write(bytes_of(dense));
                // Compare each panel boundary with a full-block WMMA tile.
                // Shuffle the same pair slots and poison all outputs on each run.
                auto project = [&](std::initializer_list<unsigned> sizes, std::vector<float>& out) {
                    check(sizes.size() <= max_split, "too many WMMA buckets");
                    routes.clear();
                    unsigned pair = 0;
                    for (unsigned n : sizes) {
                        auto& group = routes.emplace_back();
                        for (unsigned j = 0; j < n; ++j)
                            group.pairs[group.count++] = (pair++ * 7) % batch;
                    }
                    check(pair == batch, "wrong number of WMMA pairs");
                    groups.write(bytes_of(routes));
                    count.write(bytes_of(std::vector<unsigned>{unsigned(routes.size())}));
                    std::ranges::fill(out, std::numeric_limits<float>::quiet_NaN());
                    output.write(bytes_of(out));
                    launch();
                    device.sync();
                    output.read(out);
                };
                project({128}, expected);
                project({1, 16, 32, 48, 31}, result);
                exact(result, expected, "full WMMA panels");
                project({17, 33, 49, 29}, result);
                exact(result, expected, "partial WMMA panels");
                if (mad6) {
                    // A column scale of one forces generic staging without changing any weight.
                    auto ones = upload(device, bytes_of(std::vector<float>(w.groups(), 1.0f)));
                    Matrix generic = matrix;
                    generic.col_scale = reinterpret_cast<const float*>(ones.va());
                    experts.write(bytes_of(std::vector<Expert>{{generic, generic}}));
                    project({128}, result);
                    exact(result, expected, "four adjacent MAD1 states");
                }
            }
        };
        verify.template operator()<RoutedGroup>(false);
        verify.template operator()<WmmaGroup>(true);
    }
    void launch(uint64_t x, uint64_t y, unsigned batch, bool exact_t2 = false) {
        const auto* input = reinterpret_cast<const float*>(x);
        auto* output = reinterpret_cast<float*>(y);
        if (w.bits == 8) {
            const MixI8Wave32::packet_type args(input, reinterpret_cast<const int8_t*>(codes.va()),
                                               reinterpret_cast<const uint16_t*>(scales.va()),
                                               output, w.rows, w.groups(), batch);
            if (exact_t2) {
                check(batch == 2, "T=2 kernel requires two rows");
                const auto t2 = device.kernel("mix_i8_g128_gemv_wave32_t2");
                device.launch(t2, args.bytes(), {w.grid_width(), 1, 1});
            } else if (batch >= 16 && w.rows % 16 == 0) {
                device.launch(device.kernel("mix_i8_tile4"), args.bytes(), {w.rows / 16, ceil_div(batch, 8), 1});
            } else {
                device.launch(kernel, args.bytes(), {w.grid_width(), ceil_div(batch, MIX_I8_BATCH_TILE), 1});
            }
        } else {
            const auto* row = w.bf16 ? nullptr : reinterpret_cast<const float*>(scales.va());
            const auto* group = w.bf16 ? reinterpret_cast<const uint16_t*>(scales.va()) : nullptr;
            const auto* col = w.columns.empty() ? nullptr : reinterpret_cast<const float*>(columns.va());
            const unsigned run_tiles = w.run / IQR_TILE_ROWS;
            const unsigned state_mask = (1u << w.state) - 1;
            if (batch > 1) {
                const MixMad1BatchWave32::packet_type args(
                    input, reinterpret_cast<const uint8_t*>(codes.va()), row, group, col,
                    output, w.rows, w.groups(), run_tiles, state_mask, batch);
                device.launch(*batch_kernel, args.bytes(),
                              {ceil_div(w.rows, IQR_TILE_ROWS), ceil_div(batch, MIX_MAD1_BATCH_TILE), 1});
                return;
            }
            const MixMad1Wave32::packet_type args(input, reinterpret_cast<const uint8_t*>(codes.va()),
                                                 row, group, col, output, w.rows, w.groups(),
                                                 run_tiles, state_mask);
            device.launch(kernel, args.bytes(), {w.grid_width(), batch, 1});
        }
    }
};

std::vector<float> cpu_matmul(const QuantDecode& decoded, const Weights& w, std::span<const float> x) {
    const size_t batch = x.size() / w.cols;
    std::vector<float> result(batch * w.rows);
    for (size_t m = 0; m < batch; ++m) {
        for (size_t r = 0; r < w.rows; ++r) {
            std::array<float, wave> accum{};
            for (unsigned g = 0; g < w.groups(); ++g) {
                for (unsigned lane = 0; lane < wave; ++lane) {
                    for (unsigned c = 0; c < 4; ++c) {
                        const auto k = g * BLOCK_K + lane * 4 + c;
                        accum[lane] = std::fma(decoded.w_rot[r * w.cols + k], x[m * w.cols + k], accum[lane]);
                    }
                }
            }
            for (unsigned d = wave / 2; d != 0; d /= 2)
                for (unsigned lane = 0; lane < d; ++lane)
                    accum[lane] += accum[lane + d];
            result[m * w.rows + r] = accum[0];
        }
    }
    return result;
}

template<class Device>
void verify_entry(Device& device, const MixReader& reader, const MixEntry& entry) {
    const auto w = weights(reader, entry);
    Matmul matmul(device, w);
    auto x = activations(size_t(max_batch) * w.cols);
    // One-hot rotated activations isolate decoded weights at diverse lane and
    // K-group positions. The remaining inputs exercise the FP32 reduction.
    auto reference_x = fwht_f32(x);
    for (unsigned m = 0; m < 4; ++m) {
        auto row = std::span(reference_x).subspan(size_t(m) * w.cols, w.cols);
        std::ranges::fill(row, 0.0f);
        row[(m * 83 + 5) % w.cols] = 1.0f;
    }
    auto rotated = rotate(device, x);
    rotated.write(bytes_of(reference_x).first(size_t(4) * w.cols * sizeof(float)));
    const auto decoded = std::get<QuantDecode>(decode_entry(reader, entry.index));
    const auto expected = cpu_matmul(decoded, w, reference_x);
    auto output = device.allocate(expected.size() * sizeof(float));
    auto run = [&](unsigned batch, uint64_t address, bool exact_t2 = false) {
        const size_t count = size_t(batch) * w.rows;
        constexpr float sentinel = 0x1.2p36f;
        std::vector<float> result(expected.size(), sentinel);
        std::fill_n(result.begin(), count, std::numeric_limits<float>::quiet_NaN());
        output.write(bytes_of(result));
        matmul.launch(address, output.va(), batch, exact_t2);
        device.sync();
        output.read(result);
        check(std::ranges::all_of(std::span(result).subspan(count),
                                  [](float value) { return value == sentinel; }),
              "kernel wrote past the requested batch");
        result.resize(count);
        return result;
    };
    std::vector<float> singles;
    for (unsigned m = 0; m < max_batch; ++m) {
        auto result = run(1, rotated.va() + size_t(m) * w.cols * sizeof(float));
        singles.insert(singles.end(), result.begin(), result.end());
    }
    exact(singles, expected, entry.name);
    matmul.verify_grouped(rotated.va(), singles, decoded);
    exact(run(1, rotated.va()), std::span(expected).first(w.rows), "M=1 repeat");
    for (unsigned batch : {2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u, 17u, 32u, max_batch}) {
        const auto result = run(batch, rotated.va());
        const auto count = size_t(batch) * w.rows;
        exact(result, std::span(singles).first(count), "batch vs singles");
        if (w.bits == 8 && batch == 2)
            exact(run(batch, rotated.va(), true), result, "dedicated i8 T=2 vs generic batch");
        exact(run(batch, rotated.va()), result, "batch repeat");
    }
    std::cout << "T2/T3 " << entry.name << " u/i" << w.bits << " L=" << w.state << " run_rows=" << w.run
              << " N=" << w.rows << " K=" << w.cols << " M=1..8,16,17,32,64: max abs=0 max rel=0, bit exact\n";
}

template<class Device>
void verify_int8_prefill(Device& device) {
    using Quant = uka::backend::StaticKernelSpec<const float*, int8_t*, float*, uint64_t>;
    using Wmma = uka::backend::StaticKernelSpec<const int8_t*, const float*, const int8_t*,
                                          const uint16_t*, float*, unsigned, unsigned, unsigned>;
    const auto quant = device.kernel("mix_i8_prefill_quant");
    const auto wmma = device.kernel("mix_i8_prefill_wmma");

    for (const auto [m, n, k] : {std::array{16u, 16u, 128u}, std::array{19u, 67u, 384u},
                                 std::array{64u, 128u, 4096u}, std::array{65u, 128u, 2048u}}) {
        const unsigned groups = k / BLOCK_K;
        auto x = activations(size_t(m) * k);
        std::fill_n(x.begin(), BLOCK_K, 0.0f);
        std::fill_n(x.begin() + BLOCK_K, BLOCK_K, 2.5f);
        x[BLOCK_K] = 127.0f;
        x[BLOCK_K + 1] = -3.5f;
        std::vector<int8_t> a(x.size()), w(size_t(n) * k);
        std::vector<float> sx(size_t(m) * groups), y(size_t(m) * n);
        std::vector<uint16_t> sw(size_t(n) * groups);

        for (size_t g = 0; g < sx.size(); ++g) {
            const size_t start = g * BLOCK_K;
            float max_abs = 0.0f;
            for (unsigned i = 0; i < BLOCK_K; ++i)
                max_abs = std::max(max_abs, std::abs(x[start + i]));
            sx[g] = max_abs / 127.0f;
            for (unsigned i = 0; i < BLOCK_K; ++i)
                a[start + i] = sx[g] ? int8_t(std::nearbyint(x[start + i] / sx[g])) : int8_t{0};
        }
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = int8_t(int(scramble(uint32_t(i)) % 256) - 128);
        for (size_t g = 0; g < sw.size(); ++g)
            sw[g] = uint16_t(0x3c01 + g % 1024);

        const auto dx = upload(device, bytes_of(x));
        auto da = device.allocate(a.size());
        auto dsx = device.allocate(sx.size() * sizeof(float));
        const auto dw = upload(device, bytes_of(w));
        const auto dsw = upload(device, bytes_of(sw));
        auto dy = upload(device, bytes_of(std::vector<float>(y.size(), std::numeric_limits<float>::quiet_NaN())));
        const Quant::packet_type q_args(reinterpret_cast<const float*>(dx.va()),
            reinterpret_cast<int8_t*>(da.va()), reinterpret_cast<float*>(dsx.va()), sx.size());
        const Wmma::packet_type w_args(reinterpret_cast<const int8_t*>(da.va()),
            reinterpret_cast<const float*>(dsx.va()), reinterpret_cast<const int8_t*>(dw.va()),
            reinterpret_cast<const uint16_t*>(dsw.va()), reinterpret_cast<float*>(dy.va()), n, groups, m);
        auto launch = [&] {
            device.launch(quant, q_args.bytes(), {ceil_div(sx.size(), 4), 1, 1});
            device.launch(wmma, w_args.bytes(), {ceil_div(n, 64), ceil_div(m, 64), 1});
        };
        launch();
        device.sync();
        dy.read(y);
        std::vector<float> observed_scales(sx.size());
        dsx.read(observed_scales);
        exact(observed_scales, sx, "i8 prefill quant scales");

        std::vector<float> expected(y.size(), 0.0f);
        for (unsigned row = 0; row < m; ++row) {
            for (unsigned col = 0; col < n; ++col) {
                float val = 0.0f;
                for (unsigned g = 0; g < groups; ++g) {
                    const auto* ar = a.data() + size_t(row) * k + g * BLOCK_K;
                    const auto* wr = w.data() + size_t(col) * k + g * BLOCK_K;
                    int32_t dot = 0;
                    for (unsigned i = 0; i < BLOCK_K; ++i)
                        dot += int32_t(ar[i]) * int32_t(wr[i]);
                    const float ws = std::bit_cast<float>(uint32_t(sw[size_t(col) * groups + g]) << 16);
                    val = std::fma(float(dot), sx[size_t(row) * groups + g] * ws, val);
                }
                expected[size_t(row) * n + col] = val;
            }
        }
        exact(y, expected, "i8 prefill scalar vs WMMA");
        if (n % 64 == 0) {
            using Pack = uka::backend::StaticKernelSpec<const int8_t*, int8_t*, unsigned, unsigned>;
            auto packed = device.allocate(w.size());
            auto result = upload(device, bytes_of(std::vector<float>(y.size(), std::numeric_limits<float>::quiet_NaN())));
            const Pack::packet_type pack_args(reinterpret_cast<const int8_t*>(dw.va()),
                reinterpret_cast<int8_t*>(packed.va()), n, groups);
            const Wmma::packet_type args(reinterpret_cast<const int8_t*>(da.va()),
                reinterpret_cast<const float*>(dsx.va()), reinterpret_cast<const int8_t*>(packed.va()),
                reinterpret_cast<const uint16_t*>(dsw.va()), reinterpret_cast<float*>(result.va()), n, groups, m);
            device.launch(device.kernel("mix_i8_pack"), pack_args.bytes(), {n / 16, groups, 1});
            device.launch(device.kernel("mix_i8_prefill_wmma_packed"), args.bytes(), {n / 64, ceil_div(m, 64), 1});
            device.sync();
            result.read(y);
            exact(y, expected, "i8 packed WMMA vs scalar");
        }
        if constexpr (std::is_same_v<Device, HipDevice>) {
            hipGraph_t graph{};
            hipGraphExec_t exec{};
            hip_check(hipStreamBeginCapture(device.stream, hipStreamCaptureModeThreadLocal));
            launch();
            hip_check(hipStreamEndCapture(device.stream, &graph));
            hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            hip_check(hipGraphLaunch(exec, device.stream));
            device.sync();
            hip_check(hipGraphExecDestroy(exec));
            hip_check(hipGraphDestroy(graph));
            dy.read(y);
            exact(y, expected, "i8 prefill HIP graph replay");
        }
        std::cout << "i8 prefill M=" << m << " N=" << n << " K=" << k
                  << ": compared=" << y.size() << " diffs=0\n";
    }
}

template<class Device>
void verify_decode_fusions(Device& device) {
    using Swi = uka::backend::StaticKernelSpec<const float*, const float*, float*, unsigned, unsigned>;
    using Act = uka::backend::StaticKernelSpec<const float*, float*, unsigned>;
    for (unsigned k : {128u, 512u}) {
        constexpr unsigned pairs = 8;
        auto g = upload(device, bytes_of(activations(2 * pairs * k)));
        auto tmp = device.allocate(pairs * k * sizeof(float));
        auto y = device.allocate(pairs * k * sizeof(float));
        auto ref = device.allocate(pairs * k * sizeof(float));
        const auto* gate = reinterpret_cast<const float*>(g.va());
        const Act::packet_type act(gate, reinterpret_cast<float*>(tmp.va()), k);
        const Fwht128Wave32::packet_type rot(reinterpret_cast<const float*>(tmp.va()),
                                             reinterpret_cast<float*>(ref.va()), pairs * k / BLOCK_K);
        const Swi::packet_type fused(gate, gate + k, reinterpret_cast<float*>(y.va()), k / 4, k / 2);
        for (bool half : {false, true}) {
            device.launch(device.kernel("mix_routed_swiglu"), act.bytes(), {k / 128, pairs, 1});
            device.launch(device.kernel(half ? "fwht128_wave32_half" : "fwht128_wave32"),
                          rot.bytes(), {ceil_div(pairs * k, 512), 1, 1});
            device.launch(device.kernel(half ? "mix_swiglu_fwht_half" : "mix_swiglu_fwht"),
                          fused.bytes(), {1, pairs, 1});
            device.sync();
            std::vector<float> expected(pairs * k / (half ? 2 : 1)), got(expected.size());
            ref.read(expected);
            y.read(got);
            check(!std::memcmp(got.data(), expected.data(), got.size() * sizeof(float)), "SwiGLU + FWHT");
        }
    }
    constexpr unsigned rows = 64, batch = 17;
    for (unsigned k : {512u, 2048u}) {
        auto x = upload(device, bytes_of(activations(batch * k)));
        std::vector<uint8_t> w(rows * k), packed(w.size());
        for (unsigned i = 0; i < w.size(); ++i) w[i] = uint8_t((i * 71 + i / 123) % 255);
        repack_i8_g4(w, packed);
        std::vector<uint16_t> scales(rows * k / BLOCK_K);
        for (unsigned i = 0; i < scales.size(); ++i) scales[i] = 0x3b00 + i % 512;
        auto sw = upload(device, bytes_of(scales));
        auto orig = upload(device, w), g4 = upload(device, packed);
        auto run = [&](unsigned m, bool use_g4) {
            std::vector<float> result(rows * m, use_g4 ? 1.0f : -1.0f);
            auto y = upload(device, bytes_of(result));
            const MixI8Wave32::packet_type args(reinterpret_cast<const float*>(x.va()),
                reinterpret_cast<const int8_t*>(use_g4 ? g4.va() : orig.va()),
                reinterpret_cast<const uint16_t*>(sw.va()), reinterpret_cast<float*>(y.va()), rows, k / 128, m);
            const bool tile = use_g4 && m >= 16;
            const bool down = use_g4 && m == 1 && k == 512;
            const auto kernel = device.kernel(down ? "mix_i8_g4_down" : tile ? "mix_i8_tile4_g4" :
                                              use_g4 ? "mix_i8_g4" : "mix_i8_g128_gemv_wave32");
            device.launch(kernel, args.bytes(), {rows / (down ? 8u : tile ? 16u : 4u), ceil_div(m, tile ? 8 : 4), 1});
            device.sync();
            y.read(result);
            return result;
        };
        for (unsigned m : {1u, 2u, 3u, 5u, batch})
            exact(run(m, true), run(m, false), "four-group i8");

        using Multi = uka::backend::StaticKernelSpec<const float*, I8MultiProjection, unsigned, unsigned>;
        std::vector<float> result(rows, std::numeric_limits<float>::quiet_NaN());
        auto y = upload(device, bytes_of(result));
        I8MultiProjection proj{};
        proj.count = 2;
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned offset = i * rows / 2;
            proj.rows[i] = rows / 2;
            proj.codes[i] = reinterpret_cast<const uint8_t*>(g4.va()) + offset * k;
            proj.scales[i] = reinterpret_cast<const uint16_t*>(sw.va()) + offset * k / 128;
            proj.y[i] = reinterpret_cast<float*>(y.va()) + offset;
        }
        const Multi::packet_type args(reinterpret_cast<const float*>(x.va()), proj, k / 128, 1);
        device.launch(device.kernel("mix_i8_g4_multi"), args.bytes(), {rows / 4, 1, 1});
        device.sync();
        y.read(result);
        exact(result, run(1, false), "four-group multi projection");
    }
}

template<class Device>
void verify_top_head(Device& device) {
    // 128 disjoint witnesses, every signed code, a tied tail winner
    // outside the seed windows and three inactive waves in the final CTA.
    constexpr unsigned rows = 128 * 128 + 5, k = 2048, blocks = (rows + 3) / 4;
    std::vector<uint8_t> w(rows * k), packed(w.size());
    for (unsigned r = 0; r < rows; ++r)
        std::fill_n(w.begin() + r * k, k, uint8_t(int(r % 256) - 128));
    std::fill_n(w.end() - k, k, 127);
    repack_i8_g4(w, packed);
    auto codes = upload(device, packed);
    auto planes = device.allocate(rows * k / 2);
    auto radii = device.allocate(rows * sizeof(float));
    auto state = upload(device, bytes_of(std::vector<TopState>(1)));
    auto sw = upload(device, bytes_of(std::vector<uint16_t>(rows * 16, 0x3f80)));
    auto* q = reinterpret_cast<const int8_t*>(codes.va());
    auto* hi = reinterpret_cast<uint32_t*>(planes.va());
    auto* radius = reinterpret_cast<float*>(radii.va());
    auto* control = reinterpret_cast<TopState*>(state.va());
    auto* s = reinterpret_cast<const uint16_t*>(sw.va());
    auto run = [&]<class... Args>(const char* name, unsigned count, Args... args) {
        using Spec = uka::backend::StaticKernelSpec<Args...>;
        const typename Spec::packet_type params(args...);
        device.launch(device.kernel(name), params.bytes(), {count, 1, 1});
    };
    run("mix_head_top_pack", blocks, q, s, hi, radius, control, rows);
    device.sync();
    std::vector<float> bound(rows);
    radii.read(bound);
    for (float value : {1.f, -1.f, 0.f, 0x1p60f}) {
        auto input = upload(device, bytes_of(std::vector<float>(k, value)));
        auto* x = reinterpret_cast<const float*>(input.va());
        constexpr float sentinel = 0x1.3p30f;
        std::vector<float> full(rows + 3, sentinel), got(rows + 3, sentinel);
        auto ref = upload(device, bytes_of(full)), result = upload(device, bytes_of(got));
        auto* y = reinterpret_cast<float*>(result.va());
        run("mix_i8_g4", blocks, x, q, s, reinterpret_cast<float*>(ref.va()), rows, 16u, 1u);
        device.sync();
        ref.read(full);
        for (unsigned limit : {1u, 40u, 128u}) {
            run("mix_head_top_start", 1, x, control);
            run("mix_head_top_score", blocks, hi, s, x, y, rows);
            if (value == 1.f && limit == 1) {
                // Here the residual vector is constant and parallel to x.
                // Even a 1-code error in the negative centers can invalidate the bound.
                device.sync();
                result.read(got);
                for (unsigned i = 0; i < 256; ++i)
                    check(std::abs(got[i] - full[i]) <= bound[i] * std::sqrt(float(k)), "signed radius");
            }
            run("mix_head_top_seed", rows / 512, q, s, x, y, control);
            run("mix_head_kth", 1, control, limit);
            run("mix_head_refine", blocks, q, s, x, y, radius, control, rows);
            device.sync();
            result.read(got);
            auto sorted = full;
            std::nth_element(sorted.begin(), sorted.begin() + limit - 1, sorted.begin() + rows,
                             std::greater<float>());
            unsigned dropped = 0;
            for (unsigned i = 0; i < rows; ++i) {
                if (got[i] == -std::numeric_limits<float>::infinity()) {
                    check(full[i] < sorted[limit - 1], "screened possible top-k row");
                    ++dropped;
                } else {
                    check(std::bit_cast<uint32_t>(full[i]) == std::bit_cast<uint32_t>(got[i]), "top-k score");
                }
            }
            check(std::abs(value) == 1.f ? dropped > 0 : dropped == 0, "top-k fallback");
            for (unsigned i = rows; i < got.size(); ++i) check(got[i] == sentinel, "top-k tail");
        }
    }
}

template<class Device>
void verify_greedy_head(Device& device) {
    // The last five rows have no seed and the last block has three inactive
    // waves. The tail must still retain both a unique winner and a tie.
    constexpr unsigned rows = 517, k = 2048, blocks = (rows + 3) / 4;
    std::vector<uint8_t> w(rows * k), packed(w.size());
    for (unsigned i = 0; i < w.size(); ++i) w[i] = uint8_t(scramble(i));
    std::fill_n(w.begin() + 7 * k, k, 127);
    std::fill_n(w.end() - k, k, 127);
    std::fill_n(w.begin() + 40 * k, k, 128);
    repack_i8_g4(w, packed);
    auto codes = upload(device, packed);
    auto planes = device.allocate(rows * k * 3 / 8);
    auto radii = device.allocate(rows * sizeof(float));
    auto state = upload(device, bytes_of(std::vector<GreedyState>(1)));
    auto* q = reinterpret_cast<const int8_t*>(codes.va());
    auto* hi = reinterpret_cast<uint32_t*>(planes.va());
    auto* radius = reinterpret_cast<float*>(radii.va());
    auto* control = reinterpret_cast<GreedyState*>(state.va());
    auto run = [&]<class... Args>(const char* name, unsigned count, Args... args) {
        using Spec = uka::backend::StaticKernelSpec<Args...>;
        const typename Spec::packet_type params(args...);
        device.launch(device.kernel(name), params.bytes(), {count, 1, 1});
    };
    for (int mode = 0; mode < 5; ++mode) {
        auto a = activations(k);
        for (auto& v : a) v = mode == 2 ? 0.0f : std::abs(v) + 0.125f;
        if (mode == 3) a[5] = 0x1p65f;
        std::vector<uint16_t> scales(rows * 16, 0x3c00);
        if (mode == 1) scales[7 * 16] = 0x3b00;
        if (mode == 4) scales[40 * 16] = 0x5000;
        auto sw = upload(device, bytes_of(scales)), input = upload(device, bytes_of(a));
        auto* s = reinterpret_cast<const uint16_t*>(sw.va());
        auto* x = reinterpret_cast<const float*>(input.va());
        constexpr float sentinel = 0x1.3p30f;
        std::vector<float> full(rows + 3, sentinel), got(rows + 3, sentinel);
        auto ref = upload(device, bytes_of(full)), result = upload(device, bytes_of(got));
        auto* y = reinterpret_cast<float*>(result.va());
        run("mix_i8_g4", blocks, x, q, s, reinterpret_cast<float*>(ref.va()), rows, 16u, 1u);
        run("mix_head_pack", blocks, q, s, hi, radius, control, rows);
        run("mix_head_start", 1, x, control);
        run("mix_head_score", blocks, hi, s, x, y, rows);
        run("mix_head_seed", rows / 512, q, s, x, y, control);
        run("mix_head_refine", blocks, q, s, x, y, radius, control, rows);
        device.sync();
        ref.read(full);
        result.read(got);
        const float best = *std::max_element(full.begin(), full.begin() + rows);
        if (mode <= 1)
            check(best == full[rows - 1] && (mode == 0 ? best == full[7] : best > full[7]), "tail winner");
        unsigned dropped = 0;
        for (unsigned i = 0; i < rows; ++i) {
            if (got[i] == -std::numeric_limits<float>::infinity()) {
                check(full[i] < best, "screened possible winner");
                ++dropped;
            } else {
                check(std::bit_cast<uint32_t>(full[i]) == std::bit_cast<uint32_t>(got[i]), "greedy exact score");
            }
        }
        check(mode < 2 ? dropped > 0 : dropped == 0, "greedy index fallback");
        for (unsigned i = rows; i < got.size(); ++i) check(got[i] == sentinel, "greedy tail overwrite");
    }
}

template<class Device>
void verify_paired_rows(Device& device) {
    for (unsigned k : {512u, 2048u, 4096u}) {
        constexpr unsigned rows = 2048;
        std::vector<uint8_t> weight(rows * k);
        std::vector<uint16_t> scale(rows * k / BLOCK_K);
        for (unsigned i = 0; i < weight.size(); ++i) weight[i] = uint8_t(scramble(i));
        for (unsigned i = 0; i < scale.size(); ++i) scale[i] = 0x3a00 + (i % 768);
        auto w = upload(device, weight), sw = upload(device, bytes_of(scale));
        auto input = upload(device, bytes_of(activations(k)));
        auto* s = reinterpret_cast<const uint16_t*>(sw.va());
        auto* x = reinterpret_cast<const float*>(input.va());
        auto* q = reinterpret_cast<const int8_t*>(w.va());
        const unsigned groups = k / BLOCK_K;
        std::vector<float> ref(rows, 0.0f), got(rows, -1.0f);
        auto a = upload(device, bytes_of(ref)), b = upload(device, bytes_of(got));
        auto* y = reinterpret_cast<float*>(b.va());
        const MixI8Wave32::packet_type base(x, q, s, reinterpret_cast<float*>(a.va()), rows, groups, 1);
        device.launch(device.kernel("mix_i8_g128_gemv_wave32"), base.bytes(), {rows / 4, 1, 1});
        if (k == 4096) {
            const MixI8Wave32::packet_type args(x, q, s, y, rows, groups, 1);
            device.launch(device.kernel("mix_i8_g128_gemv_wave32_m1r2u4_dense"), args.bytes(), {rows / 8, 1, 1});
        } else {
            Matrix m{};
            m.codes = reinterpret_cast<const uint8_t*>(w.va());
            m.bits = 8;
            m.group_scale = s;
            auto table = upload(device, bytes_of(std::vector<Expert>{{m, m}}));
            auto ids = upload(device, bytes_of(std::vector<int32_t>{0}));
            using Routed = uka::backend::StaticKernelSpec<const Expert*, const int32_t*, const float*, float*,
                                                          unsigned, unsigned, unsigned, unsigned, bool>;
            const Routed::packet_type args(reinterpret_cast<const Expert*>(table.va()),
                reinterpret_cast<const int32_t*>(ids.va()), x, y, rows, groups, 1u, 1u, k == 512);
            device.launch(device.kernel("mix_routed_project"), args.bytes(), {rows / 8, 1, 1});
            device.sync();
        }
        device.sync();
        a.read(ref);
        b.read(got);
        exact(ref, got, "i8 paired decode");
    }
}


template<class Device>
void verify_hc_down(Device& device) {
    // One-hot rows make the expected value exact, including conversion
    // to half. Sample across K fragments, both half-waves and all tiles.
    constexpr unsigned m = 1024, n = 256, k = 8192;
    std::vector<float> x(m * k);
    auto w = activations(n * k);
    auto column = [](unsigned row) { return (row * 83 + 5) % k; };
    for (unsigned i = 0; i < m; ++i) x[i * k + column(i)] = 1;
    auto pack = [&](const std::vector<float>& values, unsigned rows) {
        using Pack = uka::backend::StaticKernelSpec<const float*, _Float16*, unsigned, unsigned>;
        auto src = upload(device, bytes_of(values));
        auto dst = device.allocate(values.size() * sizeof(_Float16));
        const Pack::packet_type args(reinterpret_cast<const float*>(src.va()),
                                     reinterpret_cast<_Float16*>(dst.va()), rows, k);
        device.launch(device.kernel("mix_hc_pack"), args.bytes(), {rows / 16, k / 64, 1});
        device.sync();
        return dst;
    };
    auto px = pack(x, m), pw = pack(w, n);
    std::vector<float> y(m * n, std::numeric_limits<float>::quiet_NaN()), expected(m * n);
    auto dst = upload(device, bytes_of(y));
    using Down = uka::backend::StaticKernelSpec<const _Float16*, const _Float16*, float*>;
    const Down::packet_type args(reinterpret_cast<const _Float16*>(pw.va()),
        reinterpret_cast<const _Float16*>(px.va()), reinterpret_cast<float*>(dst.va()));
    device.launch(device.kernel("mix_hc_down"), args.bytes(), {n / 16, m / 128, 1});
    device.sync();
    dst.read(y);
    for (unsigned i = 0; i < m; ++i)
        for (unsigned j = 0; j < n; ++j)
            expected[i * n + j] = float(_Float16(w[j * k + column(i)])) + 0.0f;
    exact(y, expected, "packed HC down");
}

template<class Device>
void verify(Device& device) {
    verify_decode_fusions(device);
    verify_greedy_head(device);
    verify_top_head(device);
    verify_paired_rows(device);
    self_test();
    verify_int8_prefill(device);
    verify_hc_down(device);
    rotate(device, activations(7 * BLOCK_K), true);

    auto all = tensors();
    constexpr std::string_view long_names[]{"u2.L12", "u3.L12", "u4.L12", "u5.L12", "u6.L12"};
    for (size_t i = 0; i < std::size(long_names); ++i) {
        auto long_run = all[4 + i];
        long_run.name = long_names[i];
        long_run.layer += 16;
        long_run.expert = long_run.slot = -1;
        long_run.shape[0] = 512;
        long_run.descriptors[1].b0 = 256;
        long_run.descriptors[1].b1 = 12;
        constexpr unsigned long_cols = 1024;
        long_run.shape[1] = long_cols;
        long_run.payloads[0] = make_codes(512, long_cols, unsigned(i) + 2);
        auto& scales = long_run.payloads[2];
        scales.clear();
        if (long_run.descriptors[2].dtype == DType::bf16) {
            for (unsigned rg = 0; rg < 512 * long_cols / BLOCK_K; ++rg)
                append(scales, uint16_t(0x3c01 + rg % 1024));
        } else {
            for (unsigned r = 0; r < 512; ++r)
                append(scales, r ? 0.001f * float(r) : -0.0f);
        }
        if (long_run.payloads.size() == 4) {
            auto& columns = long_run.payloads[3];
            columns.clear();
            for (unsigned g = 0; g < long_cols / BLOCK_K; ++g)
                append(columns, 0.75f + 0.1f * float(g));
        }
        all.push_back(std::move(long_run));
    }
    auto short_state = all[4];
    short_state.name = "u2.L10";
    short_state.layer = all.back().layer + 1;
    short_state.expert = short_state.slot = -1;
    short_state.descriptors[1].b0 = 32;
    short_state.descriptors[1].b1 = 10;
    all.push_back(std::move(short_state));

    TempFile temp;
    temp.write(Fixture(all).file);
    const auto reader = MixReader::open(temp.path);
    check(bool(reader), reader ? "" : reader.error());
    for (const auto& entry : reader->entries()) {
        const auto& enc = reader->encoding(entry.index);
        if (std::string_view(enc.scheme) == "mix.mad1" ||
            (std::string_view(enc.scheme) == "i8" && std::string_view(enc.transform) == "fwht128"))
            verify_entry(device, *reader, entry);
    }
}

struct GraphTiming {
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    hipEvent_t start{}, stop{};
    ~GraphTiming() {
        if (stop) (void)hipEventDestroy(stop);
        if (start) (void)hipEventDestroy(start);
        if (exec) (void)hipGraphExecDestroy(exec);
        if (graph) (void)hipGraphDestroy(graph);
    }
};

void benchmark(HipDevice& device, const Weights& w, std::string_view label) {
    constexpr unsigned launches = 20;
    Matmul matmul(device, w);
    auto x = rotate(device, activations(size_t(max_batch) * w.cols));
    auto y = device.allocate(size_t(max_batch) * w.rows * sizeof(float));
    for (unsigned batch : {1u, 4u, 8u, 16u, 17u, 32u, max_batch}) {
        std::vector<float> reference(size_t(batch) * w.rows);
        std::vector<float> result(reference.size(), std::numeric_limits<float>::quiet_NaN());
        y.write(bytes_of(result));
        matmul.launch(x.va(), y.va(), batch);
        device.sync();
        y.read(reference);
        y.write(bytes_of(result));

        GraphTiming timing;
        hip_check(hipStreamBeginCapture(device.stream, hipStreamCaptureModeThreadLocal));
        for (unsigned i = 0; i < launches; ++i)
            matmul.launch(x.va(), y.va(), batch);
        hip_check(hipStreamEndCapture(device.stream, &timing.graph));
        hip_check(hipGraphInstantiate(&timing.exec, timing.graph, nullptr, nullptr, 0));
        hip_check(hipEventCreate(&timing.start));
        hip_check(hipEventCreate(&timing.stop));
        for (unsigned i = 0; i < 3; ++i)
            hip_check(hipGraphLaunch(timing.exec, device.stream));
        device.sync();

        std::array<double, 7> us;
        for (auto& sample : us) {
            hip_check(hipEventRecord(timing.start, device.stream));
            hip_check(hipGraphLaunch(timing.exec, device.stream));
            hip_check(hipEventRecord(timing.stop, device.stream));
            hip_check(hipEventSynchronize(timing.stop));
            float ms = 0;
            hip_check(hipEventElapsedTime(&ms, timing.start, timing.stop));
            check(std::isfinite(ms) && ms > 0, "invalid GPU graph event time");
            sample = double(ms) * 1000 / launches;
        }
        y.read(result);
        exact(result, reference, "HIP graph vs direct launch");
        std::ranges::sort(us);
        const double median = us[us.size() / 2];
        std::cout << std::fixed << std::setprecision(2)
                  << "T4 " << label << " N=" << w.rows << " K=" << w.cols << " M=" << batch
                  << ": " << median << " us [" << us.front() << ", " << us.back() << "], "
                  << double(w.codes.size()) / (median * 1000) << " GB/s (packed code bytes per dispatch)\n";
    }
}

void benchmark_synthetic(HipDevice& device) {
    constexpr unsigned rows = 16384, cols = 8192, bits = 4;
    const auto codes = make_codes(rows, cols, bits);
    const std::vector<float> scales(rows, 0.001f);
    benchmark(device, {codes, bytes_of(scales), {}, rows, cols, bits, 12, 256, false}, "synthetic u4");
}

void benchmark_model(HipDevice& device, const std::filesystem::path& path) {
    check(!std::filesystem::exists(path.string() + ".aria2"), "MIX1 download has an aria2 sidecar");
    const auto reader = MixReader::open(path, {.deep_validate = false, .strict_v1 = false});
    check(bool(reader), reader ? "" : reader.error());
    for (const auto& entry : reader->entries()) {
        const auto& enc = reader->encoding(entry.index);
        if (std::string_view(enc.scheme) != "mix.mad1")
            continue;
        std::array<uint32_t, 2> constants;
        const auto trellis = reader->plane_span(entry.index, 1);
        check(trellis.size() == sizeof(constants), "invalid MAD1 constants size");
        std::memcpy(constants.data(), trellis.data(), trellis.size());
        if (constants != std::array{MAD_A, MAD_B})
            continue;
        verify_entry(device, *reader, entry);
        benchmark(device, weights(*reader, entry), entry.name);
        return;
    }
    throw std::runtime_error("MIX1 file has no mix.mad1 entry with the kernel MAD constants");
}

bool select_hip_gfx1201() {
    int devices = 0;
    hip_check(hipGetDeviceCount(&devices));
    for (int i = 0; i < devices; ++i) {
        hipDeviceProp_t props{};
        hip_check(hipGetDeviceProperties(&props, i));
        if (std::string_view(props.gcnArchName).starts_with("gfx1201") && props.warpSize == wave) {
            hip_check(hipSetDevice(i));
            return true;
        }
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc > 1 ? argv[1] : "";
        if (argc == 2 && mode == "--self-test") {
            self_test();
        } else if (argc == 3 && mode == "--native") {
            NativeDevice device(argv[2]);
            verify(device);
        } else if ((argc == 3 && (mode == "--hip" || mode == "--bench")) ||
                   (argc == 4 && mode == "--bench")) {
            if (!select_hip_gfx1201())
                return 77;
            HipDevice device(argv[2]);
            if (mode == "--hip")
                verify(device);
            else if (argc == 4)
                benchmark_model(device, argv[3]);
            else
                benchmark_synthetic(device);
        } else {
            throw std::runtime_error("usage: uka-mix-wave32-test --self-test | {--hip|--native|--bench} HSACO [MODEL]");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
