#pragma once

#include "native.hpp"

#include "uka/backend_boundary.hpp"

#include <array>
#include <cstring>
#include <span>
#include <stdexcept>

namespace uka::amd {

template <typename Spec> class NativeKernelLauncher {
public:
    NativeKernelLauncher(NativeQueue& queue, const KernelImage& image)
        : queue_(&queue), image_(&image) {}

    uint64_t launch(const Spec&, backend::LaunchGeometry geometry,
                    const typename Spec::packet_type& packet) const {
        if (geometry.dynamic_lds_bytes)
            throw std::invalid_argument("dynamic LDS is outside the native kernel ABI");
        if constexpr (Spec::hip_implicit_arguments) {
            constexpr size_t explicit_bytes = Spec::packet_type::size();
            constexpr size_t total_bytes =
                backend::kernarg_size_with_hip_implicit(explicit_bytes);
            std::array<std::byte, total_bytes == 0 ? 1 : total_bytes> storage{};
            std::memcpy(storage.data(), packet.bytes().data(), explicit_bytes);
            backend::write_hip_implicit_kernarg_v5(storage, explicit_bytes, geometry);
            return queue_->submit_bytes(*image_,
                                        std::span<const std::byte>(storage.data(), total_bytes),
                                        geometry.groups, geometry.threads);
        } else {
            return queue_->submit_bytes(*image_, packet.bytes(), geometry.groups,
                                        geometry.threads);
        }
    }

    uint64_t launch_after(const NativeFence& dependency,
                          backend::LaunchGeometry geometry,
                          const typename Spec::packet_type& packet) const {
        if (geometry.dynamic_lds_bytes)
            throw std::invalid_argument("dynamic LDS is outside the native kernel ABI");
        if constexpr (Spec::hip_implicit_arguments) {
            constexpr size_t explicit_bytes = Spec::packet_type::size();
            constexpr size_t total_bytes =
                backend::kernarg_size_with_hip_implicit(explicit_bytes);
            std::array<std::byte, total_bytes == 0 ? 1 : total_bytes> storage{};
            std::memcpy(storage.data(), packet.bytes().data(), explicit_bytes);
            backend::write_hip_implicit_kernarg_v5(storage, explicit_bytes, geometry);
            return queue_->submit_after_bytes(
                dependency, *image_,
                std::span<const std::byte>(storage.data(), total_bytes),
                geometry.groups, geometry.threads);
        } else {
            return queue_->submit_after_bytes(dependency, *image_, packet.bytes(),
                                              geometry.groups, geometry.threads);
        }
    }

private:
    NativeQueue* queue_;
    const KernelImage* image_;
};

} // namespace uka::amd
