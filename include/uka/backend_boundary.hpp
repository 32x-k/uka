#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

namespace uka::backend {

enum class BackendKind : uint8_t { hip, native_amd };

template <BackendKind Kind> struct BackendTag {
    static constexpr BackendKind kind = Kind;
};

using HipBackend = BackendTag<BackendKind::hip>;
using NativeAmdBackend = BackendTag<BackendKind::native_amd>;

struct LaunchGeometry {
    std::array<uint32_t, 3> groups{1, 1, 1};
    std::array<uint32_t, 3> threads{1, 1, 1};
    uint32_t dynamic_lds_bytes = 0;
};

template <typename T>
concept KernelArgument = std::is_trivially_copyable_v<T> &&
                         !std::is_array_v<T> && !std::is_reference_v<T>;

constexpr size_t hsa_align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

template <typename... Args>
    requires(sizeof...(Args) == 0 || (KernelArgument<Args> && ...))
struct HsaArgumentLayout {
    static constexpr size_t count = sizeof...(Args);

    struct Result {
        std::array<size_t, count == 0 ? 1 : count> offsets{};
        size_t end = 0;
    };

    static consteval Result compute() {
        Result result{};
        if constexpr (count != 0) {
            size_t cursor = 0;
            size_t index = 0;
            auto one = [&]<typename T>() {
                result.offsets[index] = hsa_align_up(cursor, alignof(T));
                cursor = result.offsets[index] + sizeof(T);
                ++index;
            };
            (one.template operator()<Args>(), ...);
            result.end = cursor;
        }
        return result;
    }

    static constexpr Result computed = compute();
    static constexpr std::array<size_t, count == 0 ? 1 : count> sizes{sizeof(Args)...};
    static constexpr std::array<bool, count == 0 ? 1 : count> pointers{(std::is_pointer_v<Args>)...};
    static constexpr auto offsets = computed.offsets;
    static constexpr size_t end = computed.end;
    static consteval size_t compute_alignment() {
        size_t result = 1;
        auto one = [&]<typename T>() {
            if (alignof(T) > result)
                result = alignof(T);
        };
        (one.template operator()<Args>(), ...);
        return result;
    }
    static constexpr size_t alignment = count == 0 ? 1 : compute_alignment();
    static constexpr size_t size = count == 0 ? 0 : hsa_align_up(end, 4);
};

template <typename... Args>
    requires(sizeof...(Args) == 0 || (KernelArgument<Args> && ...))
class HsaArgumentPacket {
public:
    using layout = HsaArgumentLayout<Args...>;

    explicit HsaArgumentPacket(const Args&... args)
        : HsaArgumentPacket(std::index_sequence_for<Args...>{}, args...) {}

    std::span<const std::byte> bytes() const {
        return {storage_.data(), layout::size};
    }

    static constexpr size_t size() { return layout::size; }
    static constexpr size_t alignment() { return layout::alignment; }

    template <size_t I> auto get() const {
        using T = std::tuple_element_t<I, std::tuple<Args...>>;
        T value{};
        std::memcpy(&value, storage_.data() + layout::offsets[I], sizeof(T));
        return value;
    }

private:
    template <size_t... I>
    explicit HsaArgumentPacket(std::index_sequence<I...>, const Args&... args) {
        (write<I>(args), ...);
    }

    template <size_t I, typename T> void write(const T& value) {
        static_assert(sizeof(T) <= layout::size - layout::offsets[I]);
        std::memcpy(storage_.data() + layout::offsets[I], &value, sizeof(T));
    }

    static constexpr size_t storage_size = layout::size == 0 ? 1 : layout::size;
    alignas(layout::alignment) std::array<std::byte, storage_size> storage_{};
};

struct NoImplicitArguments {};
struct HipImplicitArgumentsV5 {};

template <typename Implicit, typename... Args>
    requires(sizeof...(Args) == 0 || (KernelArgument<Args> && ...))
struct KernelSpec {
    using implicit_arguments = Implicit;
    using argument_layout = HsaArgumentLayout<Args...>;
    using argument_tuple = std::tuple<Args...>;
    using packet_type = HsaArgumentPacket<Args...>;
    static constexpr size_t argument_count = sizeof...(Args);
    static constexpr bool hip_implicit_arguments =
        std::same_as<Implicit, HipImplicitArgumentsV5>;

    std::string_view module;
    std::string_view symbol;
    uint32_t gfx_target_version = 0;
};

template <typename... Args>
using StaticKernelSpec = KernelSpec<NoImplicitArguments, Args...>;

template <typename... Args>
using HipImplicitKernelSpec = KernelSpec<HipImplicitArgumentsV5, Args...>;

inline constexpr size_t hip_implicit_kernarg_v5_bytes = 256;

constexpr size_t hip_implicit_kernarg_base(size_t explicit_bytes) {
    return hsa_align_up(explicit_bytes, 8);
}

constexpr size_t kernarg_size_with_hip_implicit(size_t explicit_bytes) {
    return hip_implicit_kernarg_base(explicit_bytes) +
           hip_implicit_kernarg_v5_bytes;
}

namespace detail {

template <typename T>
inline void write_little_endian(std::byte* destination, T value) {
    static_assert(std::is_unsigned_v<T>);
    for (size_t i = 0; i < sizeof(T); ++i)
        destination[i] = static_cast<std::byte>((value >> (i * 8)) & 0xff);
}

} // namespace detail

inline void write_hip_implicit_kernarg_v5(std::span<std::byte> kernarg,
                                          size_t explicit_bytes,
                                          LaunchGeometry geometry) {
    const size_t base = hip_implicit_kernarg_base(explicit_bytes);
    if (kernarg.size() < base + hip_implicit_kernarg_v5_bytes)
        throw std::out_of_range("kernarg storage cannot hold the HIP implicit block");
    std::memset(kernarg.data() + base, 0, hip_implicit_kernarg_v5_bytes);
    auto* implicit = kernarg.data() + base;
    for (size_t i = 0; i < 3; ++i) {
        if (!geometry.groups[i] || !geometry.threads[i] || geometry.threads[i] > UINT16_MAX)
            throw std::invalid_argument("invalid HIP implicit launch geometry");
        detail::write_little_endian<uint32_t>(implicit + i * 4, geometry.groups[i]);
        detail::write_little_endian<uint16_t>(implicit + 12 + i * 2,
                                              static_cast<uint16_t>(geometry.threads[i]));
    }
    detail::write_little_endian<uint16_t>(implicit + 64, 3);
    detail::write_little_endian<uint32_t>(implicit + 120,
                                          geometry.dynamic_lds_bytes);
}

namespace detail {

template <typename Packet, typename Tuple, typename... Args, size_t... I>
Packet make_packet_impl(std::index_sequence<I...>, const Args&... args) {
    return Packet(static_cast<std::tuple_element_t<I, Tuple>>(args)...);
}

template <typename Packet, typename Tuple, typename... Args>
Packet make_packet(const Args&... args) {
    static_assert(sizeof...(Args) == std::tuple_size_v<Tuple>);
    return make_packet_impl<Packet, Tuple, Args...>(
        std::make_index_sequence<std::tuple_size_v<Tuple>>{}, args...);
}

} // namespace detail

template <typename Backend, typename Spec>
concept KernelLaunchBackend = requires(
    Backend& backend, const Spec& spec, LaunchGeometry geometry,
    const typename Spec::packet_type& packet) {
    backend.launch(spec, geometry, packet);
};

template <typename Backend, typename Spec, typename... Args>
    requires KernelLaunchBackend<Backend, Spec>
inline decltype(auto) launch_kernel(Backend& backend, const Spec& spec,
                                    LaunchGeometry geometry, const Args&... args) {
    auto packet = detail::make_packet<typename Spec::packet_type,
                                      typename Spec::argument_tuple>(args...);
    return backend.launch(spec, geometry, packet);
}

} // namespace uka::backend
