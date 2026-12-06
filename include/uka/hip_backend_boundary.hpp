#pragma once

#include "uka/backend_boundary.hpp"

#include <hip/hip_runtime_api.h>

#include <array>
#include <utility>

namespace uka::backend {

template <typename Spec> class HipKernelLauncher {
public:
    HipKernelLauncher(const void* kernel, hipStream_t stream)
        : kernel_(kernel), stream_(stream) {}

    hipError_t launch(const Spec&, LaunchGeometry geometry,
                      const typename Spec::packet_type& packet) const {
        return launch_impl(geometry, packet,
                           std::make_index_sequence<Spec::argument_count>{});
    }

private:
    template <size_t... I>
    hipError_t launch_impl(LaunchGeometry geometry,
                           const typename Spec::packet_type& packet,
                           std::index_sequence<I...>) const {
        constexpr size_t count = Spec::argument_count;
        auto* base = const_cast<std::byte*>(packet.bytes().data());
        std::array<void*, count == 0 ? 1 : count> arguments{
            (base + Spec::argument_layout::offsets[I])...};
        return hipLaunchKernel(kernel_, dim3(geometry.groups[0], geometry.groups[1],
                                             geometry.groups[2]),
                               dim3(geometry.threads[0], geometry.threads[1],
                                    geometry.threads[2]),
                               count == 0 ? nullptr : arguments.data(),
                               geometry.dynamic_lds_bytes, stream_);
    }

    const void* kernel_;
    hipStream_t stream_;
};

} // namespace uka::backend
