# AMD native runtime source boundaries

| Directory | Layer | Responsibility |
| --- | --- | --- |
| [abi](abi/) | ABI_HW_DEFS | Interface definitions and the supported HSACO feature contract |
| [ref](ref/) | PORTED_REFERENCE | Reviewed reference implementations with provenance and per-file licenses |
| This directory | UKA_LOGIC | Queue and allocation ownership, submission policy, synchronization, and HIP fallback |

Runtime logic consumes the ABI layer. Review reference behavior against the authoritative interfaces before adapting it. Keep Linux ioctl types sourced from the installed Linux UAPI. Keep PM4 emission architecture-specific, and validate register definitions and SDMA packets against the corresponding AMD, Mesa and Linux sources before adding encoders. The P0.5 headers provide target identifiers and feature predicates for the future loader.

P1a should use the kernel-reported CWSR and control stack sizes. Require both positive values and a consistent extent before creating a native queue. If sizing is unavailable, route to HIP until a reviewed per-architecture fallback has been verified. KFD ioctl version 1.23 alone is insufficient to establish queue capabilities. Validate preemption and instruction retirement on both architectures before expanding native dispatch.

Use `python3 scripts/check_native_upstream.py` to validate recorded upstream references offline and add `--fetch` to compare live fingerprints. The watcher ignores selected formatting and metadata changes according to each source type. Review flagged projections in context before updating fingerprints or porting changes. Pass `--against-dir DIR` with `--fetch` to display a normalized diff for changes. The directory must contain the original source named by its manifest ID, and the tool verifies its fingerprint before comparing. Neither mode writes to the repository.
