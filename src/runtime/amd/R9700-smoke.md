# R9700 queue smoke diagnosis

On 2026-12-06 the R9700 at PCI bus 67 opened a native compute queue with GTT queue pointers. With WPTR on its own page, the CPU published four dwords and rang the doorbell. The observed RPTR and fence were both zero at timeout. A separate experiment submitted the same PM4 IB through an AQL vendor packet. WPTR advanced to one packet and completion again timed out. Both builds completed their native gfx1151 smoke.

The host reported a WPTR BO pin failure during the earlier experiments. The USERPTR queue-pointer configuration returned EPERM from CREATE_QUEUE. GTT queue creation succeeded. The MES REMOVE_QUEUE and SUSPEND timeouts, HQD deactivation failure and subsequent queue reset concern teardown. They do not establish which instruction or mapping first stalled the queue.

An independent HIP executable selected gfx1201, allocated device memory, and timed out during a one-thread kernel launch before the host reached its post-launch check. The identical executable on gfx1151 completed the launch, synchronized, copied the expected value back, and freed the allocation. This comparison establishes the state of the devices after the native experiments. It does not identify what caused the initial R9700 failure.

For a fresh comparison, verify the ordinary HIP marker on gfx1201 before the first native submission. Preserve both exit codes, the native recorder snapshot and kernel messages across submission and destruction. A clean native pass requires fence value one, successful queue destruction and complete allocation cleanup.
