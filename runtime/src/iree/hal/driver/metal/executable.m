// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/executable.h"

#include <inttypes.h>
#include <string.h>

#include "iree/hal/driver/metal/slab_provider.h"

typedef struct iree_hal_metal_executable_t {
  iree_hal_executable_t base;
  iree_allocator_t host_allocator;
  // Retained library containing every export.
  id<MTLLibrary> library;
  // Parsed metadata borrowing names from the trailing executable copy.
  iree_hal_metal_executable_info_t info;
  // Number of entries in |pipelines| (equal to info.export_count).
  iree_host_size_t pipeline_count;
  // Compiled exports in metadata order.
  iree_hal_metal_pipeline_t* pipelines;
  // Retained; keeps workgroup storage pools resident until destruction.
  iree_hal_slab_provider_t* slab_provider;
  // Process-unique nonzero id naming this executable in profiles.
  uint64_t profile_id;
  // + trailing executable data copy
} iree_hal_metal_executable_t;

static const iree_hal_executable_vtable_t iree_hal_metal_executable_vtable;

static iree_atomic_int64_t iree_hal_metal_executable_next_profile_id = IREE_ATOMIC_VAR_INIT(1);

static iree_hal_metal_executable_t* iree_hal_metal_executable_cast(
    iree_hal_executable_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_metal_executable_vtable);
  return (iree_hal_metal_executable_t*)base_value;
}

bool iree_hal_metal_executable_isa(iree_hal_executable_t* executable) {
  return iree_hal_resource_is(executable, &iree_hal_metal_executable_vtable);
}

uint64_t iree_hal_metal_executable_profile_id(iree_hal_executable_t* executable) {
  return iree_hal_metal_executable_cast(executable)->profile_id;
}

static iree_status_t iree_hal_metal_status_from_error(iree_status_code_t code, const char* what,
                                                      NSError* error) {
  const char* message = error ? [[error localizedDescription] UTF8String] : "unknown error";
  return iree_make_status(code, "%s: %s", what, message ? message : "");
}

static iree_status_t iree_hal_metal_executable_load_library(
    id<MTLDevice> device, const iree_hal_metal_executable_info_t* info,
    id<MTLLibrary>* out_library) {
  *out_library = nil;
  // The executable owns the container bytes for its lifetime, so the dispatch
  // data borrows them without a destructor.
  dispatch_data_t data = dispatch_data_create(info->library.data, info->library.data_length, NULL,
                                              ^{
                                              });
  NSError* error = nil;
  IREE_TRACE_ZONE_BEGIN_NAMED(z0, "newLibraryWithData");
  id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
  IREE_TRACE_ZONE_END(z0);
  dispatch_release(data);
  if (!library) {
    return iree_hal_metal_status_from_error(IREE_STATUS_INVALID_ARGUMENT,
                                            "Metal library loading failed", error);
  }
  *out_library = library;
  return iree_ok_status();
}

// Allocates the export's workgroup storage pool: enough slots for every
// threadgroup of the export the device can keep resident, followed by their
// zeroed occupancy words. A workgroup therefore never waits for a slot held by
// a workgroup that is not resident, and the pool size is independent of the
// dispatch grid.
static iree_status_t iree_hal_metal_executable_create_workgroup_storage_pool(
    const iree_hal_metal_executable_device_t* device,
    const iree_hal_metal_export_metadata_t* metadata, iree_hal_metal_pipeline_t* pipeline) {
  const iree_hal_metal_workgroup_storage_pool_layout_t layout =
      iree_hal_metal_workgroup_storage_pool_layout(metadata, device->resident_thread_capacity);
  if (layout.byte_length > device->device.maxBufferLength) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "Metal export '%.*s' workgroup storage pool of %u slots of %u bytes "
                            "exceeds the maximum buffer length",
                            (int)metadata->name.size, metadata->name.data, layout.slot_count,
                            metadata->workgroup_storage_byte_length);
  }
  id<MTLBuffer> pool = [device->device
      newBufferWithLength:(NSUInteger)layout.byte_length
                  options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
  if (!pool) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "Metal failed to allocate %" PRIu64
                            " bytes of workgroup storage for export '%.*s'",
                            layout.byte_length, (int)metadata->name.size, metadata->name.data);
  }
  if ((pool.gpuAddress % IREE_HAL_METAL_WORKGROUP_STORAGE_ALIGNMENT) != 0) {
    [pool release];
    return iree_make_status(IREE_STATUS_INTERNAL, "Metal buffer address is not aligned to %u bytes",
                            IREE_HAL_METAL_WORKGROUP_STORAGE_ALIGNMENT);
  }
  memset((uint8_t*)pool.contents + layout.occupancy_offset, 0,
         (size_t)(layout.byte_length - layout.occupancy_offset));
  iree_hal_metal_slab_provider_make_resident(device->slab_provider, pool);
  pipeline->workgroup_storage_pool = pool;
  pipeline->workgroup_storage_pool_descriptor =
      (iree_hal_metal_workgroup_storage_pool_descriptor_t){
          .base_address = pool.gpuAddress,
          .slot_count = layout.slot_count,
      };
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_executable_create_pipeline(
    const iree_hal_metal_executable_device_t* executable_device, id<MTLLibrary> library,
    const iree_hal_metal_export_metadata_t* metadata, iree_hal_metal_pipeline_t* out_pipeline) {
  id<MTLDevice> device = executable_device->device;
  NSString* name = [[[NSString alloc] initWithBytes:metadata->name.data
                                             length:metadata->name.size
                                           encoding:NSUTF8StringEncoding] autorelease];
  id<MTLFunction> function = name ? [[library newFunctionWithName:name] autorelease] : nil;
  if (!function) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "Metal executable export '%.*s' is not a function "
                            "in the compiled library",
                            (int)metadata->name.size, metadata->name.data);
  }
  if (function.functionType != MTLFunctionTypeKernel) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal executable export '%.*s' is not a kernel",
                            (int)metadata->name.size, metadata->name.data);
  }
  NSError* error = nil;
  IREE_TRACE_ZONE_BEGIN_NAMED(z0, "newComputePipelineState");
  id<MTLComputePipelineState> pipeline_state = [device newComputePipelineStateWithFunction:function
                                                                                     error:&error];
  IREE_TRACE_ZONE_END(z0);
  if (!pipeline_state) {
    return iree_hal_metal_status_from_error(IREE_STATUS_INVALID_ARGUMENT,
                                            "Metal pipeline creation failed", error);
  }
  const uint64_t invocations = (uint64_t)metadata->workgroup_size[0] * metadata->workgroup_size[1] *
                               metadata->workgroup_size[2];
  if (invocations > pipeline_state.maxTotalThreadsPerThreadgroup) {
    NSUInteger maximum = pipeline_state.maxTotalThreadsPerThreadgroup;
    [pipeline_state release];
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal export '%.*s' workgroup size %ux%ux%u exceeds the pipeline "
                            "maximum of %" PRIu64 " threads",
                            (int)metadata->name.size, metadata->name.data,
                            metadata->workgroup_size[0], metadata->workgroup_size[1],
                            metadata->workgroup_size[2], (uint64_t)maximum);
  }
  if (metadata->subgroup_size != 0 &&
      pipeline_state.threadExecutionWidth != metadata->subgroup_size) {
    NSUInteger width = pipeline_state.threadExecutionWidth;
    [pipeline_state release];
    return iree_make_status(IREE_STATUS_INCOMPATIBLE,
                            "Metal export '%.*s' requires SIMD width %u but the pipeline executes "
                            "with width %" PRIu64,
                            (int)metadata->name.size, metadata->name.data, metadata->subgroup_size,
                            (uint64_t)width);
  }
  out_pipeline->pipeline_state = pipeline_state;
  out_pipeline->metadata = metadata;
  out_pipeline->push_block_length =
      iree_max(metadata->root_offset + metadata->root_length,
               metadata->constant_offset + metadata->constant_byte_length);
  if (metadata->workgroup_storage_byte_length != 0) {
    out_pipeline->push_block_length =
        iree_max(out_pipeline->push_block_length,
                 metadata->workgroup_storage_offset +
                     (uint32_t)sizeof(iree_hal_metal_workgroup_storage_pool_descriptor_t));
    iree_status_t status = iree_hal_metal_executable_create_workgroup_storage_pool(
        executable_device, metadata, out_pipeline);
    if (!iree_status_is_ok(status)) {
      [out_pipeline->pipeline_state release];
      out_pipeline->pipeline_state = nil;
    }
    return status;
  }
  return iree_ok_status();
}

iree_status_t iree_hal_metal_executable_create(const iree_hal_metal_executable_device_t* device,
                                               const iree_hal_queue_family_t* queue_family,
                                               const iree_hal_executable_load_params_t* params,
                                               iree_allocator_t host_allocator,
                                               iree_hal_executable_t** out_executable) {
  IREE_ASSERT_ARGUMENT(params);
  IREE_ASSERT_ARGUMENT(out_executable);
  *out_executable = NULL;
  IREE_TRACE_ZONE_BEGIN(z0);

  if (params->constant_count != 0) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "Metal executables do not support executable-level specialization "
                            "constants");
  }

  // Parse a copy of the source so export names outlive the caller's data.
  // The pipeline count is only known after parsing, so the source copy lives in
  // its own allocation tail and pipelines are allocated separately.
  const iree_host_size_t source_length = params->executable_data.data_length;
  iree_hal_metal_executable_t* executable = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, sizeof(*executable) + source_length,
                                (void**)&executable));
  memset(executable, 0, sizeof(*executable));
  iree_hal_executable_initialize(queue_family, &iree_hal_metal_executable_vtable,
                                 &executable->base);
  executable->host_allocator = host_allocator;
  executable->profile_id = (uint64_t)iree_atomic_fetch_add(
      &iree_hal_metal_executable_next_profile_id, 1, iree_memory_order_relaxed);
  executable->slab_provider = device->slab_provider;
  iree_hal_slab_provider_retain(executable->slab_provider);
  uint8_t* source_copy = (uint8_t*)executable + sizeof(*executable);
  memcpy(source_copy, params->executable_data.data, source_length);

  iree_status_t status = iree_hal_metal_executable_info_parse(
      iree_make_const_byte_span(source_copy, source_length), host_allocator, &executable->info);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, executable->info.export_count,
                                         sizeof(executable->pipelines[0]),
                                         (void**)&executable->pipelines);
  }
  iree_time_t library_start_time = 0;
  iree_time_t pipeline_start_time = 0;
  iree_time_t pipeline_end_time = 0;
  @autoreleasepool {
    if (iree_status_is_ok(status)) {
      memset(executable->pipelines, 0,
             executable->info.export_count * sizeof(executable->pipelines[0]));
      library_start_time = iree_time_now();
      status = iree_hal_metal_executable_load_library(device->device, &executable->info,
                                                      &executable->library);
      pipeline_start_time = iree_time_now();
    }
    for (iree_host_size_t i = 0; iree_status_is_ok(status) && i < executable->info.export_count;
         ++i) {
      status = iree_hal_metal_executable_create_pipeline(
          device, executable->library, &executable->info.exports[i], &executable->pipelines[i]);
      if (iree_status_is_ok(status)) {
        ++executable->pipeline_count;
      }
    }
    pipeline_end_time = iree_time_now();
  }

  if (device->journal) {
    const iree_hal_metal_journal_executable_info_t journal_info = {
        .library_hash = iree_hal_metal_journal_hash_bytes(executable->info.library),
        .library_length = executable->info.library.data_length,
        .export_count = executable->info.export_count,
        .export_names = executable->info.export_count ? &executable->info.exports[0].name : NULL,
        .export_name_stride = sizeof(executable->info.exports[0]),
        .library_load_duration = pipeline_start_time ? pipeline_start_time - library_start_time : 0,
        .pipeline_compile_duration =
            pipeline_start_time ? pipeline_end_time - pipeline_start_time : 0,
        .status_code = iree_status_code(status),
    };
    iree_hal_metal_journal_record_executable_load(device->journal, &journal_info);
  }

  if (iree_status_is_ok(status)) {
    *out_executable = &executable->base;
  } else {
    iree_hal_executable_release(&executable->base);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_hal_metal_executable_destroy(iree_hal_executable_t* base_executable) {
  iree_hal_metal_executable_t* executable = iree_hal_metal_executable_cast(base_executable);
  iree_allocator_t host_allocator = executable->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);
  for (iree_host_size_t i = 0; i < executable->pipeline_count; ++i) {
    iree_hal_metal_pipeline_t* pipeline = &executable->pipelines[i];
    if (pipeline->workgroup_storage_pool) {
      iree_hal_metal_slab_provider_evict(executable->slab_provider,
                                         pipeline->workgroup_storage_pool);
      [pipeline->workgroup_storage_pool release];
    }
    [pipeline->pipeline_state release];
  }
  iree_hal_slab_provider_release(executable->slab_provider);
  iree_allocator_free(host_allocator, executable->pipelines);
  [executable->library release];
  iree_hal_metal_executable_info_deinitialize(&executable->info, host_allocator);
  iree_allocator_free(host_allocator, executable);
  IREE_TRACE_ZONE_END(z0);
}

iree_status_t iree_hal_metal_executable_lookup_pipeline(
    iree_hal_executable_t* base_executable, iree_hal_executable_function_t function,
    const iree_hal_metal_pipeline_t** out_pipeline) {
  iree_hal_metal_executable_t* executable = iree_hal_metal_executable_cast(base_executable);
  if (!iree_hal_executable_function_is_index_in_range(function, executable->pipeline_count)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "function id %" PRIu64 " out of range; executable has %" PRIhsz
                            " exports",
                            function.value, executable->pipeline_count);
  }
  *out_pipeline = &executable->pipelines[iree_hal_executable_function_index(function)];
  return iree_ok_status();
}

static iree_host_size_t iree_hal_metal_executable_function_count(
    iree_hal_executable_t* base_executable) {
  return iree_hal_metal_executable_cast(base_executable)->pipeline_count;
}

static iree_status_t iree_hal_metal_executable_function_info(
    iree_hal_executable_t* base_executable, iree_hal_executable_function_t function,
    iree_hal_executable_function_info_t* out_info) {
  const iree_hal_metal_pipeline_t* pipeline = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_metal_executable_lookup_pipeline(base_executable, function, &pipeline));
  memset(out_info, 0, sizeof(*out_info));
  const iree_hal_metal_export_metadata_t* metadata = pipeline->metadata;
  out_info->name = metadata->name;
  out_info->constant_byte_length = metadata->constant_byte_length;
  out_info->binding_count = metadata->binding_count;
  out_info->parameter_count = metadata->parameter_count;
  out_info->maximum_workgroup_invocations =
      (uint32_t)pipeline->pipeline_state.maxTotalThreadsPerThreadgroup;
  memcpy(out_info->workgroup_size, metadata->workgroup_size, sizeof(out_info->workgroup_size));
  out_info->resource_usage.provided_flags =
      IREE_HAL_EXECUTABLE_FUNCTION_RESOURCE_FLAG_WORKGROUP_LOCAL_MEMORY;
  out_info->resource_usage.fixed_workgroup_local_memory_size =
      (uint32_t)pipeline->pipeline_state.staticThreadgroupMemoryLength;
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_executable_function_parameters(
    iree_hal_executable_t* base_executable, iree_hal_executable_function_t function,
    iree_host_size_t capacity, iree_hal_executable_function_parameter_t* out_parameters) {
  IREE_ASSERT_ARGUMENT(out_parameters || capacity == 0);
  const iree_hal_metal_pipeline_t* pipeline = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_metal_executable_lookup_pipeline(base_executable, function, &pipeline));
  const iree_hal_metal_export_metadata_t* metadata = pipeline->metadata;
  const iree_host_size_t copy_count =
      iree_min(capacity, (iree_host_size_t)metadata->parameter_count);
  for (iree_host_size_t i = 0; i < copy_count; ++i) {
    const iree_hal_metal_bda_parameter_t* source = &metadata->parameters[i];
    iree_hal_executable_function_parameter_t* target = &out_parameters[i];
    *target = (iree_hal_executable_function_parameter_t){
        .type = source->type,
        .size = source->size,
        .offset = source->offset,
    };
    if (source->type == IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT) {
      target->flags = IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_FLAG_NATIVE_ABI_OFFSET;
      target->native_abi_offset = (uint16_t)(metadata->constant_offset + source->offset);
    }
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_executable_lookup_function_by_name(
    iree_hal_executable_t* base_executable, iree_string_view_t name,
    iree_hal_executable_function_t* out_function) {
  iree_hal_metal_executable_t* executable = iree_hal_metal_executable_cast(base_executable);
  for (iree_host_size_t i = 0; i < executable->pipeline_count; ++i) {
    if (iree_string_view_equal(executable->pipelines[i].metadata->name, name)) {
      *out_function = iree_hal_executable_function_from_index((uint32_t)i);
      return iree_ok_status();
    }
  }
  return iree_make_status(IREE_STATUS_NOT_FOUND, "export '%.*s' not found in executable",
                          (int)name.size, name.data);
}

static iree_status_t iree_hal_metal_executable_try_lookup_global_by_name(
    iree_hal_executable_t* base_executable, iree_string_view_t name, bool* out_found,
    iree_hal_executable_global_t* out_global) {
  *out_found = false;
  *out_global = iree_hal_executable_global_invalid();
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_executable_global_info(
    iree_hal_executable_t* base_executable, iree_hal_executable_global_t global,
    iree_hal_executable_global_info_t* out_info) {
  return iree_make_status(IREE_STATUS_NOT_FOUND, "Metal executables expose no globals");
}

static iree_status_t iree_hal_metal_executable_global_buffer(iree_hal_executable_t* base_executable,
                                                             iree_hal_executable_global_t global,
                                                             iree_hal_buffer_t** out_buffer) {
  return iree_make_status(IREE_STATUS_NOT_FOUND, "Metal executables expose no globals");
}

static const iree_hal_executable_vtable_t iree_hal_metal_executable_vtable = {
    .destroy = iree_hal_metal_executable_destroy,
    .function_count = iree_hal_metal_executable_function_count,
    .function_info = iree_hal_metal_executable_function_info,
    .function_parameters = iree_hal_metal_executable_function_parameters,
    .lookup_function_by_name = iree_hal_metal_executable_lookup_function_by_name,
    .try_lookup_global_by_name = iree_hal_metal_executable_try_lookup_global_by_name,
    .global_info = iree_hal_metal_executable_global_info,
    .global_buffer = iree_hal_metal_executable_global_buffer,
};
