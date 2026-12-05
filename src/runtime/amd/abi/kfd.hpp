#pragma once
#include <cstddef>
#include <cstdint>
#include <linux/kfd_ioctl.h>
static_assert(sizeof(kfd_ioctl_create_queue_args) == 96);
static_assert(alignof(kfd_ioctl_create_queue_args) == 8);
static_assert(offsetof(kfd_ioctl_create_queue_args, ctx_save_restore_size) ==
              80);
static_assert(sizeof(kfd_ioctl_alloc_memory_of_gpu_args) == 40);
static_assert(offsetof(kfd_ioctl_alloc_memory_of_gpu_args, mmap_offset) == 24);
static_assert(sizeof(kfd_ioctl_map_memory_to_gpu_args) == 24);
