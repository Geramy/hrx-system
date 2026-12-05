// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/device.h"

#import <IOKit/IOKitLib.h>
#include <mach/mach_time.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "iree/async/frontier_tracker.h"
#include "iree/async/notification.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/hal/driver/metal/builtins.h"
#include "iree/hal/driver/metal/command_buffer.h"
#include "iree/hal/driver/metal/executable.h"
#include "iree/hal/driver/metal/profile.h"
#include "iree/hal/driver/metal/queue.h"
#include "iree/hal/driver/metal/semaphore.h"
#include "iree/hal/driver/metal/slab_provider.h"
#include "iree/hal/memory/cpu_slab_provider.h"
#include "iree/hal/memory/host_memory_backend.h"
#include "iree/hal/utils/device_spec_builder.h"
#include "iree/hal/utils/file_registry.h"

// Alignment of buffers within slabs that dispatches may address.
#define IREE_HAL_METAL_BUFFER_ALIGNMENT 64

typedef struct iree_hal_metal_device_t {
  iree_hal_resource_t resource;
  iree_string_view_t identifier;
  iree_allocator_t host_allocator;
  iree_hal_allocator_t* device_allocator;

  // Retained Metal device and the residency set holding every allocation.
  id<MTLDevice> device;
  id<MTLResidencySet> residency_set;

  // Upper bound on simultaneously resident work-items; see
  // iree_hal_metal_executable_device_t.
  uint32_t resident_thread_capacity;

  // Native resources exposed to explicit slab-pool construction.
  iree_hal_host_memory_backend_t memory_backend;

  // Fill and copy pipelines shared by every queue.
  iree_hal_metal_builtins_t builtins;

  // Retained for the device lifetime so proactor threads outlive semaphores.
  iree_async_proactor_pool_t* proactor_pool;
  iree_async_proactor_t* proactor;
  iree_hal_device_event_sink_t event_sink;
  iree_hal_channel_provider_t* channel_provider;
  iree_hal_device_spec_t* device_spec;
  iree_hal_device_topology_info_t topology_info;
  iree_hal_queue_family_t queue_family;

  // Submission journal enabled by LOOM_METAL_JOURNAL, or NULL. Outlives the
  // queue, whose teardown drains completion handlers that write to it.
  iree_hal_metal_journal_t* journal;

  // Active profiling session, or NULL; see iree_hal_device_profiling_begin.
  iree_hal_metal_profile_recorder_t* profile_recorder;
  // Last clock-correlation sample id written in the session.
  uint64_t profile_clock_sample_id;

  iree_host_size_t queue_count;
  iree_hal_metal_queue_t queue;
  // + trailing identifier storage
} iree_hal_metal_device_t;

static const iree_hal_device_vtable_t iree_hal_metal_device_vtable;

// GPU cores assumed when the registry does not report a count: the largest
// Apple GPU (M-series Ultra) has 80.
#define IREE_HAL_METAL_FALLBACK_GPU_CORE_COUNT 80u

// Returns the GPU core count the IORegistry reports for |device|
// ("gpu-core-count" on its accelerator service), or zero when unavailable.
static uint32_t iree_hal_metal_query_gpu_core_count(id<MTLDevice> device) {
  uint32_t core_count = 0;
  io_registry_entry_t entry =
      IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(device.registryID));
  if (entry == IO_OBJECT_NULL) {
    return 0;
  }
  CFTypeRef value = IORegistryEntrySearchCFProperty(
      entry, kIOServicePlane, CFSTR("gpu-core-count"), kCFAllocatorDefault,
      kIORegistryIterateRecursively | kIORegistryIterateParents);
  if (value) {
    if (CFGetTypeID(value) == CFNumberGetTypeID()) {
      int32_t count = 0;
      if (CFNumberGetValue((CFNumberRef)value, kCFNumberSInt32Type, &count) && count > 0) {
        core_count = (uint32_t)count;
      }
    }
    CFRelease(value);
  }
  IOObjectRelease(entry);
  return core_count;
}

static void iree_hal_metal_device_clear_topology_info(iree_hal_metal_device_t* device);

static iree_hal_metal_device_t* iree_hal_metal_device_cast(iree_hal_device_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_metal_device_vtable);
  return (iree_hal_metal_device_t*)base_value;
}

static bool iree_hal_metal_device_query_pool_epoch(void* user_data, iree_async_axis_t axis,
                                                   uint64_t epoch) {
  iree_hal_metal_device_t* device = (iree_hal_metal_device_t*)user_data;
  return device->queue.frontier_tracker &&
         iree_async_frontier_tracker_query_epoch(device->queue.frontier_tracker, axis, epoch);
}

// Returns the exact executable target key for the newest Apple GPU family
// |mtl_device| runs, or an empty key when it runs neither modeled family.
static iree_string_view_t iree_hal_metal_device_exact_target_key(id<MTLDevice> mtl_device) {
  if (@available(macOS 26.2, *)) {
    if ([mtl_device supportsFamily:MTLGPUFamilyApple10]) {
      return IREE_SV(IREE_HAL_METAL_EXECUTABLE_TARGET_KEY_APPLE10);
    }
  }
  if ([mtl_device supportsFamily:MTLGPUFamilyApple9]) {
    return IREE_SV(IREE_HAL_METAL_EXECUTABLE_TARGET_KEY_APPLE9);
  }
  return iree_string_view_empty();
}

static bool iree_hal_metal_executable_target_key_is_supported(iree_string_view_t target_key) {
  return iree_string_view_equal(target_key, IREE_SV(IREE_HAL_METAL_EXECUTABLE_TARGET_KEY)) ||
         iree_string_view_equal(target_key, IREE_SV(IREE_HAL_METAL_EXECUTABLE_TARGET_KEY_APPLE9)) ||
         iree_string_view_equal(target_key, IREE_SV(IREE_HAL_METAL_EXECUTABLE_TARGET_KEY_APPLE10));
}

// Returns the newest Apple GPU family |mtl_device| supports, for the journal.
static iree_string_view_t iree_hal_metal_device_gpu_family_name(id<MTLDevice> mtl_device) {
  if (@available(macOS 26.2, *)) {
    if ([mtl_device supportsFamily:MTLGPUFamilyApple10]) {
      return IREE_SV("apple10");
    }
  }
  if ([mtl_device supportsFamily:MTLGPUFamilyApple9]) {
    return IREE_SV("apple9");
  }
  if ([mtl_device supportsFamily:MTLGPUFamilyApple8]) {
    return IREE_SV("apple8");
  }
  if ([mtl_device supportsFamily:MTLGPUFamilyApple7]) {
    return IREE_SV("apple7");
  }
  return IREE_SV("unknown");
}

// Opens the journal named by LOOM_METAL_JOURNAL, if any, and records the
// device. Leaves |out_journal| NULL when the variable is unset.
static iree_status_t iree_hal_metal_device_open_journal(id<MTLDevice> mtl_device,
                                                        uint32_t gpu_core_count,
                                                        iree_allocator_t host_allocator,
                                                        iree_hal_metal_journal_t** out_journal) {
  *out_journal = NULL;
  iree_hal_metal_journal_options_t options;
  iree_hal_metal_journal_options_from_environment(&options);
  if (!iree_hal_metal_journal_options_enabled(&options)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_hal_metal_journal_create(&options, host_allocator, out_journal));
  @autoreleasepool {
    const char* name = mtl_device.name.UTF8String;
    const char* architecture = NULL;
    if (@available(macOS 14.0, *)) {
      architecture = mtl_device.architecture.name.UTF8String;
    }
    const char* os_version = [NSProcessInfo processInfo].operatingSystemVersionString.UTF8String;
    const iree_hal_metal_journal_device_info_t info = {
        .name = name ? iree_make_cstring_view(name) : iree_string_view_empty(),
        .architecture =
            architecture ? iree_make_cstring_view(architecture) : iree_string_view_empty(),
        .gpu_family = iree_hal_metal_device_gpu_family_name(mtl_device),
        .os_version = os_version ? iree_make_cstring_view(os_version) : iree_string_view_empty(),
        .registry_id = mtl_device.registryID,
        .gpu_core_count = gpu_core_count,
        .recommended_working_set_bytes = mtl_device.recommendedMaxWorkingSetSize,
    };
    iree_hal_metal_journal_record_device_create(*out_journal, &info);
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_device_spec_create(iree_string_view_t identifier,
                                                       id<MTLDevice> mtl_device,
                                                       uint32_t gpu_core_count,
                                                       iree_allocator_t host_allocator,
                                                       iree_hal_device_spec_t** out_device_spec) {
  const char* name = [mtl_device.name UTF8String];
  iree_string_view_t display_name = name ? iree_make_cstring_view(name) : identifier;
  iree_hal_physical_device_spec_t physical_device = {
      .identity =
          {
              .display_name = display_name,
              .backend_path = identifier,
              .flags = IREE_HAL_PHYSICAL_DEVICE_IDENTITY_FLAG_NONE,
          },
      .physical_ordinal = 0,
      .partition_ordinal = 0,
      .partition_count = 1,
      .physical_device_affinity = 1ull,
  };
  iree_hal_device_identity_spec_t identity = {
      .logical_device_id = identifier,
      .display_name = display_name,
      .driver_id = IREE_SV("metal"),
      .backend_id = IREE_SV("metal"),
      .physical_device_count = 1,
      .physical_devices = &physical_device,
      .flags = IREE_HAL_DEVICE_IDENTITY_FLAG_NONE,
  };
  const iree_hal_queue_priority_t queue_priorities[] = {
      IREE_HAL_QUEUE_PRIORITY_NORMAL,
  };
  // The single queue dispatches across every GPU core as one indivisible
  // resource. An unreported core count leaves the family without execution
  // capacity, so compilers keep capacity-derived values unresolved.
  const iree_hal_queue_execution_resource_group_spec_t resource_group = {
      .minimum_selected_resource_count = 1,
  };
  const iree_hal_queue_execution_resource_spec_t execution_resource = {
      .group_ordinal = 0,
      .first_execution_unit_ordinal = 0,
      .execution_unit_count = gpu_core_count,
  };
  iree_hal_queue_family_spec_t queue_family = {
      .name = IREE_SV("default"),
      .provisioned_queue_count = 1,
      .priority_count = IREE_ARRAYSIZE(queue_priorities),
      .priorities = queue_priorities,
      .execution_unit_count = gpu_core_count,
      .execution_resource_group_count = gpu_core_count ? 1 : 0,
      .execution_resource_groups = gpu_core_count ? &resource_group : NULL,
      .execution_resource_count = gpu_core_count ? 1 : 0,
      .execution_resources = gpu_core_count ? &execution_resource : NULL,
      .physical_device_affinity = 1ull,
      .role_flags = IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH |
                    IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER |
                    IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_HOST_CALL,
      .flags = IREE_HAL_QUEUE_FAMILY_SPEC_FLAG_NONE,
  };
  // Queue timestamps are GPU-domain ticks from sampleTimestamps:gpuTimestamp:.
  // On Apple GPUs that domain is the CPU timestamp domain, nanoseconds of
  // mach_absolute_time; the family publishes it only when the device reports
  // that identity, so a device with a different GPU clock stays unsupported
  // rather than advertising a wrong rate.
  MTLTimestamp cpu_timestamp = 0;
  MTLTimestamp gpu_timestamp = 0;
  [mtl_device sampleTimestamps:&cpu_timestamp gpuTimestamp:&gpu_timestamp];
  iree_hal_device_timing_spec_t timing = {0};
  if (gpu_timestamp != 0 && gpu_timestamp == cpu_timestamp) {
    queue_family.timestamp_frequency_hz = 1000000000ull;
    queue_family.timestamp_valid_bits = 64;
    timing.timestamp_frequency_hz = queue_family.timestamp_frequency_hz;
    timing.timestamp_valid_bits = queue_family.timestamp_valid_bits;
    timing.flags = IREE_HAL_DEVICE_TIMING_SPEC_FLAG_DEVICE_TIMESTAMPS;
  }
  // Profiling sessions correlate clocks with sampleTimestamps:gpuTimestamp:.
  // Dispatch events time encoder stages, which needs stage-boundary timestamp
  // sampling; splitting a command buffer into one encoder per stage, ordered
  // by fences, changes how it executes.
  timing.flags |= IREE_HAL_DEVICE_TIMING_SPEC_FLAG_HOST_CORRELATION;
  if (iree_hal_metal_stage_timestamp_counter_set(mtl_device)) {
    timing.flags |= IREE_HAL_DEVICE_TIMING_SPEC_FLAG_DISPATCH_EVENTS |
                    IREE_HAL_DEVICE_TIMING_SPEC_FLAG_PROFILING_PERTURBS_EXECUTION;
  }
  iree_hal_device_queue_spec_t queues = {
      .family_count = 1,
      .families = &queue_family,
      .flags = IREE_HAL_DEVICE_QUEUE_SPEC_FLAG_NONE,
  };
  iree_hal_memory_heap_spec_t memory_heap = {
      .name = IREE_SV("host"),
      .capacity_bytes = mtl_device.recommendedMaxWorkingSetSize,
      .allocation_granularity = 1,
      .allocation_alignment = IREE_HAL_METAL_BUFFER_ALIGNMENT,
      .maximum_allocation_size = mtl_device.maxBufferLength,
      .physical_device_affinity = 1ull,
      .flags = IREE_HAL_MEMORY_HEAP_SPEC_FLAG_NONE,
  };
  iree_hal_memory_type_spec_t memory_type = {
      .heap_index = 0,
      .memory_type = IREE_HAL_METAL_SLAB_PROVIDER_MEMORY_TYPE,
      .allowed_buffer_usage = IREE_HAL_METAL_SLAB_PROVIDER_BUFFER_USAGE,
      .allowed_memory_access = IREE_HAL_MEMORY_ACCESS_ALL,
      .minimum_alignment = IREE_HAL_METAL_BUFFER_ALIGNMENT,
      .optimal_transfer_granularity = 4,
      .atomic_operations =
          iree_hal_atomic_operation_capabilities_for_host(IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL),
      .flags = IREE_HAL_MEMORY_TYPE_SPEC_FLAG_NONE,
  };
  iree_hal_device_memory_spec_t memory = {
      .heap_count = 1,
      .heaps = &memory_heap,
      .memory_type_count = 1,
      .memory_types = &memory_type,
      .flags = IREE_HAL_DEVICE_MEMORY_SPEC_FLAG_NONE,
  };
  const MTLSize max_threads = mtl_device.maxThreadsPerThreadgroup;
  iree_hal_device_dispatch_spec_t dispatch = {
      .launch.maximum_workgroup_invocations = (uint32_t)max_threads.width,
      .launch.maximum_workgroup_size =
          {
              (uint32_t)max_threads.width,
              (uint32_t)max_threads.height,
              (uint32_t)max_threads.depth,
          },
      .launch.maximum_workgroup_count = {UINT32_MAX, 65535, 65535},
      .subgroup.default_size = 32,
      .subgroup.minimum_size = 32,
      .subgroup.maximum_size = 32,
      .subgroup.supported_size_mask = 32,
      .execution.unit_count = gpu_core_count ? gpu_core_count : 1,
      .execution.group_count = 1,
      .execution.maximum_workgroup_local_memory_size =
          (uint32_t)mtl_device.maxThreadgroupMemoryLength,
      .addressing.pointer_size_bits = 64,
      .addressing.address_space_bits = 64,
      .addressing.minimum_buffer_device_address_alignment = 16,
      .flags = IREE_HAL_DEVICE_DISPATCH_SPEC_FLAG_NONE,
  };
  const iree_hal_executable_target_t exact_executable_target = {
      .family = IREE_SV(IREE_HAL_METAL_EXECUTABLE_TARGET_FAMILY),
      .target_key = iree_hal_metal_device_exact_target_key(mtl_device),
      .kind = IREE_HAL_EXECUTABLE_TARGET_KIND_EXACT,
      .priority = 100,
      .physical_device_affinity = 1ull,
      .flags = IREE_HAL_EXECUTABLE_TARGET_FLAG_NONE,
  };
  iree_hal_executable_target_t executable_target = {
      .family = IREE_SV(IREE_HAL_METAL_EXECUTABLE_TARGET_FAMILY),
      .target_key = IREE_SV(IREE_HAL_METAL_EXECUTABLE_TARGET_KEY),
      .kind = IREE_HAL_EXECUTABLE_TARGET_KIND_GENERIC,
      .priority = 50,
      .physical_device_affinity = 1ull,
      .flags = IREE_HAL_EXECUTABLE_TARGET_FLAG_NONE,
  };

  iree_hal_device_spec_builder_t builder;
  iree_hal_device_spec_builder_initialize(host_allocator, &builder);
  iree_status_t status = iree_hal_device_spec_builder_set_identity(&builder, &identity);
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_set_memory(&builder, &memory);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_set_queues(&builder, &queues);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_set_dispatch(&builder, &dispatch);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_set_timing(&builder, &timing);
  }
  if (iree_status_is_ok(status) && !iree_string_view_is_empty(exact_executable_target.target_key)) {
    status = iree_hal_device_spec_builder_add_executable_target(&builder, &exact_executable_target);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_add_executable_target(&builder, &executable_target);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_finalize(&builder, out_device_spec);
  }
  iree_hal_device_spec_builder_deinitialize(&builder);
  return status;
}

iree_status_t iree_hal_metal_device_create(iree_string_view_t identifier, id<MTLDevice> mtl_device,
                                           const iree_hal_device_create_params_t* create_params,
                                           iree_allocator_t host_allocator,
                                           iree_hal_device_t** out_device) {
  IREE_ASSERT_ARGUMENT(create_params);
  IREE_ASSERT_ARGUMENT(out_device);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_device = NULL;

  IREE_RETURN_AND_END_ZONE_IF_ERROR(z0,
                                    iree_hal_device_create_params_verify_runtime_features(
                                        create_params, IREE_HAL_DEVICE_RUNTIME_FEATURE_FLAG_NONE));
  if (!create_params->proactor_pool) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "Metal devices require a proactor pool");
  }

  iree_hal_metal_device_t* device = NULL;
  const iree_host_size_t total_size = sizeof(*device) + identifier.size;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, total_size, (void**)&device));
  memset(device, 0, total_size);
  iree_hal_resource_initialize(&iree_hal_metal_device_vtable, &device->resource);
  iree_string_view_append_to_buffer(identifier, &device->identifier,
                                    (char*)device + total_size - identifier.size);
  device->host_allocator = host_allocator;
  device->device = [mtl_device retain];
  const uint32_t reported_gpu_core_count = iree_hal_metal_query_gpu_core_count(mtl_device);
  const uint32_t gpu_core_count =
      reported_gpu_core_count ? reported_gpu_core_count : IREE_HAL_METAL_FALLBACK_GPU_CORE_COUNT;
  device->resident_thread_capacity = gpu_core_count * IREE_HAL_METAL_MAX_RESIDENT_THREADS_PER_CORE;
  device->proactor_pool = create_params->proactor_pool;
  device->event_sink = create_params->event_sink;
  iree_async_proactor_pool_retain(device->proactor_pool);

  iree_status_t status = iree_ok_status();
  @autoreleasepool {
    MTLResidencySetDescriptor* descriptor = [[MTLResidencySetDescriptor new] autorelease];
    descriptor.label = @"iree.hal.metal.allocations";
    NSError* error = nil;
    device->residency_set = [mtl_device newResidencySetWithDescriptor:descriptor error:&error];
    if (!device->residency_set) {
      status =
          iree_make_status(IREE_STATUS_UNAVAILABLE, "Metal residency set creation failed: %s",
                           error ? [[error localizedDescription] UTF8String] : "unknown error");
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_metal_device_open_journal(mtl_device, reported_gpu_core_count, host_allocator,
                                                &device->journal);
  }
  if (iree_status_is_ok(status)) {
    status = iree_async_proactor_pool_get(device->proactor_pool, 0, &device->proactor);
  }
  if (iree_status_is_ok(status)) {
    status = iree_async_notification_create(device->proactor, IREE_ASYNC_NOTIFICATION_FLAG_NONE,
                                            &device->memory_backend.notification);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_metal_device_spec_create(identifier, mtl_device, reported_gpu_core_count,
                                               host_allocator, &device->device_spec);
  }
  if (iree_status_is_ok(status)) {
    const iree_hal_device_queue_spec_t* queue_spec =
        iree_hal_device_spec_queues(device->device_spec);
    iree_hal_queue_family_initialize((iree_hal_device_t*)device, /*ordinal=*/0,
                                     &queue_spec->families[0], &device->queue_family);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_metal_builtins_initialize(mtl_device, &device->builtins);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_metal_slab_provider_create(mtl_device, device->residency_set, host_allocator,
                                                 &device->memory_backend.slab_provider);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_shared_slab_provider_create(host_allocator,
                                                  &device->memory_backend.mapping_provider);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_metal_queue_initialize(&device->queue_family, (iree_hal_device_t*)device,
                                             mtl_device, device->residency_set, &device->builtins,
                                             device->memory_backend.slab_provider, device->proactor,
                                             device->journal, host_allocator, &device->queue);
    if (iree_status_is_ok(status)) {
      device->queue_count = 1;
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_allocator_create_heap(host_allocator, &device->device_allocator);
  }

  if (iree_status_is_ok(status)) {
    iree_hal_host_memory_backend_initialize(device->memory_backend.slab_provider,
                                            device->memory_backend.mapping_provider,
                                            device->memory_backend.notification,
                                            (iree_hal_pool_epoch_query_t){
                                                .fn = iree_hal_metal_device_query_pool_epoch,
                                                .user_data = device,
                                            },
                                            device->event_sink, &device->memory_backend);
    // Host virtual buffers remap process pages that Metal cannot execute
    // against: dispatch only resolves addresses inside Metal slabs, and an
    // MTLBuffer wrapping a remapped range would not follow later remaps.
    // Declining them makes elastic pools fail at creation instead of at the
    // first dispatch.
    device->memory_backend.base.query_virtual_buffer = NULL;
    device->memory_backend.base.create_virtual_buffer = NULL;
    *out_device = (iree_hal_device_t*)device;
  } else {
    iree_hal_device_release((iree_hal_device_t*)device);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_hal_metal_device_destroy(iree_hal_device_t* base_device) {
  iree_hal_metal_device_t* device = iree_hal_metal_device_cast(base_device);
  iree_allocator_t host_allocator = device->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_hal_allocator_release(device->device_allocator);
  iree_hal_metal_device_clear_topology_info(device);
  if (device->profile_recorder) {
    iree_hal_metal_queue_profiling_end(&device->queue);
    iree_status_ignore(iree_hal_metal_profile_recorder_end(device->profile_recorder));
    iree_hal_metal_profile_recorder_free(device->profile_recorder);
    device->profile_recorder = NULL;
  }
  if (device->queue_count != 0) {
    iree_atomic_ref_count_abort_if_uses(&device->queue.base.resource.ref_count);
    iree_hal_queue_release(&device->queue.base);
    device->queue_count = 0;
  }
  if (device->journal) {
    iree_hal_metal_journal_record_device_destroy(device->journal);
    iree_hal_metal_journal_destroy(device->journal);
    device->journal = NULL;
  }
  iree_hal_slab_provider_release(device->memory_backend.mapping_provider);
  iree_hal_slab_provider_release(device->memory_backend.slab_provider);
  iree_hal_metal_builtins_deinitialize(&device->builtins);
  iree_async_notification_release(device->memory_backend.notification);
  iree_hal_channel_provider_release(device->channel_provider);
  iree_hal_device_spec_release(device->device_spec);
  [device->residency_set release];
  [device->device release];
  iree_async_proactor_pool_release(device->proactor_pool);
  iree_allocator_free(host_allocator, device);

  IREE_TRACE_ZONE_END(z0);
}

static iree_string_view_t iree_hal_metal_device_id(iree_hal_device_t* base_device) {
  return iree_hal_metal_device_cast(base_device)->identifier;
}

static iree_allocator_t iree_hal_metal_device_host_allocator(iree_hal_device_t* base_device) {
  return iree_hal_metal_device_cast(base_device)->host_allocator;
}

static iree_hal_allocator_t* iree_hal_metal_device_allocator(iree_hal_device_t* base_device) {
  return iree_hal_metal_device_cast(base_device)->device_allocator;
}

static void iree_hal_metal_replace_channel_provider(iree_hal_device_t* base_device,
                                                    iree_hal_channel_provider_t* new_provider) {
  iree_hal_metal_device_t* device = iree_hal_metal_device_cast(base_device);
  iree_hal_channel_provider_retain(new_provider);
  iree_hal_channel_provider_release(device->channel_provider);
  device->channel_provider = new_provider;
}

static iree_status_t iree_hal_metal_device_trim(iree_hal_device_t* base_device) {
  return iree_ok_status();
}

static const iree_hal_device_spec_t* iree_hal_metal_device_spec(iree_hal_device_t* base_device) {
  return iree_hal_metal_device_cast(base_device)->device_spec;
}

static const iree_hal_memory_backend_t* iree_hal_metal_device_memory_backend(
    iree_hal_device_t* base_device) {
  return &iree_hal_metal_device_cast(base_device)->memory_backend.base;
}

static const iree_hal_queue_family_t* iree_hal_metal_device_queue_family(
    iree_hal_device_t* base_device, iree_hal_queue_family_ordinal_t family_ordinal) {
  iree_hal_metal_device_t* device = iree_hal_metal_device_cast(base_device);
  return family_ordinal == 0 ? &device->queue_family : NULL;
}

static iree_hal_queue_t* iree_hal_metal_device_queue(iree_hal_device_t* base_device,
                                                     iree_hal_queue_family_ordinal_t family_ordinal,
                                                     iree_hal_queue_ordinal_t queue_ordinal) {
  iree_hal_metal_device_t* device = iree_hal_metal_device_cast(base_device);
  if (family_ordinal != 0 || queue_ordinal >= device->queue_count) {
    return NULL;
  }
  return &device->queue.base;
}

static iree_status_t iree_hal_metal_device_sample_observation(
    iree_hal_device_t* base_device, iree_hal_device_observation_flags_t requested_flags,
    iree_hal_device_observation_t* out_observation) {
  iree_hal_metal_device_t* device = iree_hal_metal_device_cast(base_device);
  if (iree_any_bit_set(requested_flags, IREE_HAL_DEVICE_OBSERVATION_FLAG_MEMORY)) {
    IREE_RETURN_IF_ERROR(iree_hal_device_observation_populate_memory_total_from_spec(
        device->device_spec, out_observation));
  }
  return iree_ok_status();
}

static const iree_hal_device_topology_info_t* iree_hal_metal_device_topology_info(
    iree_hal_device_t* base_device) {
  return &iree_hal_metal_device_cast(base_device)->topology_info;
}

static void iree_hal_metal_device_clear_topology_info(iree_hal_metal_device_t* device) {
  if (device->queue.frontier_tracker) {
    iree_async_frontier_tracker_retire_axis(device->queue.frontier_tracker, device->queue.axis,
                                            iree_status_from_code(IREE_STATUS_CANCELLED));
    iree_async_frontier_tracker_release(device->queue.frontier_tracker);
    device->queue.frontier_tracker = NULL;
    device->queue.axis = 0;
  }
  memset(&device->topology_info, 0, sizeof(device->topology_info));
}

static iree_status_t iree_hal_metal_device_refine_topology_edge(iree_hal_device_t* src_device,
                                                                iree_hal_device_t* dst_device,
                                                                iree_hal_topology_edge_t* edge) {
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_device_assign_topology_info(
    iree_hal_device_t* base_device, const iree_hal_device_topology_info_t* topology_info) {
  iree_hal_metal_device_t* device = iree_hal_metal_device_cast(base_device);
  if (!topology_info) {
    iree_hal_metal_device_clear_topology_info(device);
    return iree_ok_status();
  }
  iree_async_frontier_tracker_t* frontier_tracker = topology_info->frontier.tracker;
  iree_async_axis_t axis = topology_info->frontier.base_axis;
  IREE_RETURN_IF_ERROR(
      iree_async_frontier_tracker_register_axis(frontier_tracker, axis, /*semaphore=*/NULL));
  iree_hal_metal_device_clear_topology_info(device);
  device->topology_info = *topology_info;
  device->queue.frontier_tracker = frontier_tracker;
  device->queue.axis = axis;
  iree_async_frontier_tracker_retain(device->queue.frontier_tracker);
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_device_create_channel(
    iree_hal_device_t* base_device, iree_hal_queue_family_affinity_t queue_family_affinity,
    iree_hal_channel_params_t params, iree_hal_channel_t** out_channel) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "Metal devices do not support collective channels");
}

static iree_status_t iree_hal_metal_device_create_command_buffer(
    iree_hal_device_t* base_device, const iree_hal_queue_family_t* queue_family,
    iree_hal_command_buffer_mode_t mode, iree_hal_command_category_t command_categories,
    iree_host_size_t binding_capacity, iree_hal_command_buffer_t** out_command_buffer) {
  iree_hal_metal_device_t* device = iree_hal_metal_device_cast(base_device);
  return iree_hal_metal_command_buffer_create(
      iree_hal_metal_queue_block_pool(&device->queue), queue_family, mode, command_categories,
      binding_capacity, device->host_allocator, out_command_buffer);
}

static iree_status_t iree_hal_metal_device_load_executable(
    iree_hal_device_t* base_device, const iree_hal_queue_family_t* queue_family,
    const iree_hal_executable_target_t* target,
    const iree_hal_executable_load_params_t* load_params, iree_hal_executable_t** out_executable) {
  iree_hal_metal_device_t* device = iree_hal_metal_device_cast(base_device);
  if (IREE_UNLIKELY(!iree_string_view_equal(target->family,
                                            IREE_SV(IREE_HAL_METAL_EXECUTABLE_TARGET_FAMILY)) ||
                    !iree_hal_metal_executable_target_key_is_supported(target->target_key))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal executable target must be '%s:%s' or an Apple GPU family "
                            "form of it",
                            IREE_HAL_METAL_EXECUTABLE_TARGET_FAMILY,
                            IREE_HAL_METAL_EXECUTABLE_TARGET_KEY);
  }
  const iree_hal_metal_executable_device_t executable_device = {
      .device = device->device,
      .slab_provider = device->memory_backend.slab_provider,
      .resident_thread_capacity = device->resident_thread_capacity,
      .journal = device->journal,
  };
  return iree_hal_metal_executable_create(&executable_device, queue_family, load_params,
                                          device->host_allocator, out_executable);
}

static iree_status_t iree_hal_metal_device_import_file(
    iree_hal_device_t* base_device, iree_hal_pool_t* storage_pool,
    iree_hal_queue_family_affinity_t queue_family_affinity, iree_hal_memory_access_t access,
    iree_io_file_handle_t* handle, iree_hal_external_file_flags_t flags,
    iree_hal_file_t** out_file) {
  (void)queue_family_affinity;
  (void)flags;
  iree_hal_metal_device_t* device = iree_hal_metal_device_cast(base_device);
  // Queue file transfers run on the host against shared buffer storage, so any
  // synchronous file representation the registry produces is sufficient.
  return iree_hal_file_from_handle(storage_pool, access, handle, device->proactor,
                                   device->host_allocator, out_file);
}

static iree_status_t iree_hal_metal_device_create_semaphore(
    iree_hal_device_t* base_device, iree_hal_queue_family_affinity_t queue_family_affinity,
    uint64_t initial_value, iree_hal_semaphore_flags_t flags,
    iree_hal_semaphore_t** out_semaphore) {
  iree_hal_metal_device_t* device = iree_hal_metal_device_cast(base_device);
  return iree_hal_metal_semaphore_create(device->device, device->proactor, initial_value, flags,
                                         device->host_allocator, out_semaphore);
}

static iree_hal_semaphore_compatibility_t iree_hal_metal_device_query_semaphore_compatibility(
    iree_hal_device_t* base_device, iree_hal_semaphore_t* semaphore) {
  return IREE_HAL_SEMAPHORE_COMPATIBILITY_ALL;
}

// Samples the GPU timestamp domain against the host clocks.
//
// sampleTimestamps: documents its CPU value only as "the timestamp on the
// CPU"; it is classified per sample as mach ticks or nanoseconds of the same
// uptime clock by whichever host reading it is nearer to, so the record is
// right on hosts where the two scales differ (24 MHz ticks on Apple silicon).
static void iree_hal_metal_device_sample_clock(
    iree_hal_metal_device_t* device, iree_hal_profile_clock_correlation_record_t* out_record) {
  mach_timebase_info_data_t timebase = {0, 0};
  mach_timebase_info(&timebase);
  if (timebase.numer == 0 || timebase.denom == 0) {
    timebase.numer = timebase.denom = 1;
  }
  MTLTimestamp cpu_timestamp = 0;
  MTLTimestamp gpu_timestamp = 0;
  const iree_time_t host_time_begin = iree_time_now();
  const uint64_t ticks_before = mach_absolute_time();
  [device->device sampleTimestamps:&cpu_timestamp gpuTimestamp:&gpu_timestamp];
  const uint64_t ticks_after = mach_absolute_time();
  const iree_time_t host_time_end = iree_time_now();
  const uint64_t ticks_mid = ticks_before + (ticks_after - ticks_before) / 2;
  const uint64_t ns_mid = ticks_mid * timebase.numer / timebase.denom;
  const uint64_t tick_distance =
      cpu_timestamp > ticks_mid ? cpu_timestamp - ticks_mid : ticks_mid - cpu_timestamp;
  const uint64_t ns_distance =
      cpu_timestamp > ns_mid ? cpu_timestamp - ns_mid : ns_mid - cpu_timestamp;
  const bool cpu_in_ticks = tick_distance <= ns_distance;
  const uint64_t cpu_ticks =
      cpu_in_ticks ? cpu_timestamp : cpu_timestamp * timebase.denom / timebase.numer;

  iree_hal_profile_clock_correlation_record_t record =
      iree_hal_profile_clock_correlation_record_default();
  record.physical_device_ordinal = 0;
  record.sample_id = ++device->profile_clock_sample_id;
  record.flags = IREE_HAL_PROFILE_CLOCK_CORRELATION_FLAG_HOST_CPU_TIMESTAMP |
                 IREE_HAL_PROFILE_CLOCK_CORRELATION_FLAG_HOST_SYSTEM_TIMESTAMP |
                 IREE_HAL_PROFILE_CLOCK_CORRELATION_FLAG_HOST_TIME_BRACKET;
  if (gpu_timestamp != 0) {
    record.flags |= IREE_HAL_PROFILE_CLOCK_CORRELATION_FLAG_DEVICE_TICK;
    record.device_tick = gpu_timestamp;
  }
  record.host_cpu_timestamp_ns = cpu_ticks * timebase.numer / timebase.denom;
  record.host_system_timestamp = cpu_ticks;
  record.host_system_frequency_hz = 1000000000ull * timebase.denom / timebase.numer;
  record.host_time_begin_ns = host_time_begin;
  record.host_time_end_ns = host_time_end;
  *out_record = record;
}

static iree_status_t iree_hal_metal_device_write_clock_correlation(
    iree_hal_metal_device_t* device) {
  iree_hal_profile_clock_correlation_record_t record;
  iree_hal_metal_device_sample_clock(device, &record);
  return iree_hal_metal_profile_recorder_write_clock_correlations(device->profile_recorder, 1,
                                                                  &record);
}

// Stage granularity of profiled submissions, from LOOM_METAL_PROFILE_STAGE:
// "barrier" (default) times each barrier-separated wave with its concurrency
// intact; "command" times each command alone, serializing waves.
static iree_status_t iree_hal_metal_device_profile_stage_mode(
    iree_hal_metal_profile_stage_mode_t* out_mode) {
  const char* value = getenv("LOOM_METAL_PROFILE_STAGE");
  return iree_hal_metal_profile_stage_mode_parse(
      value ? iree_make_cstring_view(value) : iree_string_view_empty(), out_mode);
}

static iree_status_t iree_hal_metal_device_profiling_begin(
    iree_hal_device_t* base_device, const iree_hal_device_profiling_options_t* options,
    iree_hal_profile_session_id_t session_id) {
  iree_hal_metal_device_t* device = iree_hal_metal_device_cast(base_device);
  if (device->profile_recorder) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "Metal device profiling is already active");
  }
  iree_hal_metal_profile_stage_mode_t stage_mode = IREE_HAL_METAL_PROFILE_STAGE_MODE_BARRIER;
  IREE_RETURN_IF_ERROR(iree_hal_metal_device_profile_stage_mode(&stage_mode));

  iree_hal_metal_profile_recorder_options_t recorder_options;
  memset(&recorder_options, 0, sizeof(recorder_options));
  recorder_options.session_id = session_id;
  recorder_options.device_record = iree_hal_profile_device_record_default();
  recorder_options.device_record.physical_device_ordinal = 0;
  recorder_options.device_record.queue_count = (uint32_t)device->queue_count;
  // Stage timestamps are in the GPU domain of sampleTimestamps:gpuTimestamp:.
  // Its rate is published only when the spec established it; otherwise tools
  // scale ticks by fitting the clock correlations written at begin, flush, and
  // end.
  const iree_hal_device_timing_spec_t* timing = iree_hal_device_spec_timing(device->device_spec);
  if (iree_any_bit_set(timing->flags, IREE_HAL_DEVICE_TIMING_SPEC_FLAG_DEVICE_TIMESTAMPS)) {
    recorder_options.device_record.flags |= IREE_HAL_PROFILE_DEVICE_FLAG_TIMESTAMP_FREQUENCY;
    recorder_options.device_record.timestamp_frequency_hz = timing->timestamp_frequency_hz;
  }
  recorder_options.queue_record = iree_hal_profile_queue_record_default();
  recorder_options.queue_record.physical_device_ordinal = 0;
  recorder_options.queue_record.queue_ordinal = 0;
  recorder_options.queue_record.stream_id = 1;

  iree_hal_metal_profile_recorder_t* recorder = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_metal_profile_recorder_allocate(
      &recorder_options, options, device->host_allocator, &recorder));
  if (!recorder) {
    return iree_ok_status();
  }
  device->profile_recorder = recorder;
  device->profile_clock_sample_id = 0;
  iree_status_t status = iree_hal_metal_queue_profiling_begin(&device->queue, recorder, stage_mode);
  if (iree_status_is_ok(status)) {
    status = iree_hal_metal_device_write_clock_correlation(device);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_metal_queue_profiling_end(&device->queue);
    status = iree_status_join(status, iree_hal_metal_profile_recorder_end(recorder));
    iree_hal_metal_profile_recorder_free(recorder);
    device->profile_recorder = NULL;
  }
  return status;
}

static iree_status_t iree_hal_metal_device_profiling_flush(iree_hal_device_t* base_device) {
  iree_hal_metal_device_t* device = iree_hal_metal_device_cast(base_device);
  if (!device->profile_recorder) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_hal_metal_device_write_clock_correlation(device));
  return iree_hal_metal_profile_recorder_flush(device->profile_recorder);
}

static iree_status_t iree_hal_metal_device_profiling_end(iree_hal_device_t* base_device) {
  iree_hal_metal_device_t* device = iree_hal_metal_device_cast(base_device);
  iree_hal_metal_profile_recorder_t* recorder = device->profile_recorder;
  if (!recorder) {
    return iree_ok_status();
  }
  iree_hal_metal_queue_profiling_end(&device->queue);
  iree_status_t status = iree_hal_metal_device_write_clock_correlation(device);
  status = iree_status_join(status, iree_hal_metal_profile_recorder_end(recorder));
  iree_hal_metal_profile_recorder_free(recorder);
  device->profile_recorder = NULL;
  return status;
}

static const iree_hal_device_vtable_t iree_hal_metal_device_vtable = {
    .destroy = iree_hal_metal_device_destroy,
    .id = iree_hal_metal_device_id,
    .host_allocator = iree_hal_metal_device_host_allocator,
    .device_allocator = iree_hal_metal_device_allocator,
    .replace_channel_provider = iree_hal_metal_replace_channel_provider,
    .trim = iree_hal_metal_device_trim,
    .device_spec = iree_hal_metal_device_spec,
    .queue_family = iree_hal_metal_device_queue_family,
    .queue = iree_hal_metal_device_queue,
    .sample_observation = iree_hal_metal_device_sample_observation,
    .topology_info = iree_hal_metal_device_topology_info,
    .refine_topology_edge = iree_hal_metal_device_refine_topology_edge,
    .assign_topology_info = iree_hal_metal_device_assign_topology_info,
    .create_channel = iree_hal_metal_device_create_channel,
    .create_command_buffer = iree_hal_metal_device_create_command_buffer,
    .load_executable = iree_hal_metal_device_load_executable,
    .import_file = iree_hal_metal_device_import_file,
    .create_semaphore = iree_hal_metal_device_create_semaphore,
    .query_semaphore_compatibility = iree_hal_metal_device_query_semaphore_compatibility,
    .profiling_begin = iree_hal_metal_device_profiling_begin,
    .profiling_flush = iree_hal_metal_device_profiling_flush,
    .profiling_end = iree_hal_metal_device_profiling_end,
    .memory_backend = iree_hal_metal_device_memory_backend,
};
