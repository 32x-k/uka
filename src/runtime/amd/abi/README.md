# AMD ABI and hardware definitions

Use Linux UAPI `linux/kfd_ioctl.h` for ioctl layouts, AMD/Mesa/Linux for architecture-specific packets and registers, and the LLVM AMDGPU ABI for ELF, metadata and kernel descriptor layouts. Keep packet layouts in per-architecture definitions when adding them.

`hsaco_allowlist.hpp` defines feature predicates for the initial native loader. A loader must validate the ELF loadable segments, memory bounds, permissions, the architecture flags and the HSA metadata. Resolve the descriptor by its metadata `.symbol`, validate its section bounds and executable entry point, and verify descriptor fields against metadata before using it. Validate argument offsets, sizes and kinds before packing them. Static LDS is bounded by the architecture trait, and the initial loader must reject requests for dynamic LDS. Unsupported features route to HIP.
