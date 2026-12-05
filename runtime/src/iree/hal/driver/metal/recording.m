// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/recording.h"

#include <inttypes.h>
#include <string.h>
#include <unistd.h>

#include "iree/hal/driver/metal/executable.h"
#include "iree/hal/driver/metal/slab_provider.h"

// Layout of the hidden root block at the start of buffer(0); matches
// iree_hal_vulkan_bda_dispatch_root_v1_t.
typedef struct iree_hal_metal_bda_root_v1_t {
  uint64_t binding_table_address;
  uint64_t constants_address;
  uint32_t binding_base;
  uint32_t constant_base;
  uint32_t flags;
  uint32_t reserved0;
} iree_hal_metal_bda_root_v1_t;
static_assert(sizeof(iree_hal_metal_bda_root_v1_t) == IREE_HAL_METAL_BDA_ROOT_BYTE_LENGTH,
              "BDA root layout");

// Largest push block accepted by setBytes:length:atIndex:.
#define IREE_HAL_METAL_MAX_PUSH_BLOCK_LENGTH 4096

typedef enum iree_hal_metal_command_type_e {
  IREE_HAL_METAL_COMMAND_FILL = 0,
  IREE_HAL_METAL_COMMAND_UPDATE,
  IREE_HAL_METAL_COMMAND_COPY,
  IREE_HAL_METAL_COMMAND_DISPATCH,
} iree_hal_metal_command_type_t;

struct iree_hal_metal_command_t {
  iree_hal_metal_command_t* next;
  iree_hal_metal_command_type_t type;
  // Orders this command after every prior command in the recording.
  bool barrier_before;
  // HAL command index: the ordinal of the recording call that produced this
  // command, counting barriers and statically empty dispatches.
  uint32_t command_index;
  // HAL command index of the last barrier folded into |barrier_before|.
  uint32_t barrier_index;
  union {
    struct {
      iree_hal_buffer_ref_t target_ref;
      iree_hal_fill_region_t region;
      uint32_t pattern;
      uint32_t pattern_length;
    } fill;
    struct {
      iree_hal_buffer_ref_t target_ref;
      // Region with packed source strides over |data|.
      iree_hal_transfer_region_t region;
      const uint8_t* data;
      iree_host_size_t length;
      iree_host_size_t staging_offset;
    } update;
    struct {
      iree_hal_buffer_ref_t source_ref;
      iree_hal_buffer_ref_t target_ref;
      iree_hal_transfer_region_t region;
    } copy;
    struct {
      const iree_hal_metal_pipeline_t* pipeline;
      // Executable owning |pipeline| and the pipeline's function ordinal, for
      // profile attribution.
      iree_hal_executable_t* executable;
      uint32_t function_ordinal;
      uint32_t workgroup_size[3];
      uint32_t workgroup_count[3];
      iree_hal_buffer_ref_t workgroup_count_ref;
      iree_hal_dispatch_flags_t flags;
      const uint8_t* constants;
      uint32_t constants_length;
      const iree_hal_buffer_ref_t* bindings;
      uint32_t binding_count;
      iree_host_size_t staging_offset;
    } dispatch;
  };
};

iree_status_t iree_hal_metal_recording_initialize(iree_arena_block_pool_t* block_pool,
                                                  bool retain_resources,
                                                  iree_hal_metal_recording_t* out_recording) {
  memset(out_recording, 0, sizeof(*out_recording));
  iree_arena_initialize(block_pool, &out_recording->arena);
  if (retain_resources) {
    iree_status_t status = iree_hal_resource_set_allocate(block_pool, &out_recording->resource_set);
    if (!iree_status_is_ok(status)) {
      iree_arena_deinitialize(&out_recording->arena);
      return status;
    }
  }
  return iree_ok_status();
}

void iree_hal_metal_recording_deinitialize(iree_hal_metal_recording_t* recording) {
  if (recording->resource_set) {
    iree_hal_resource_set_free(recording->resource_set);
    recording->resource_set = NULL;
  }
  iree_arena_deinitialize(&recording->arena);
  recording->head = recording->tail = NULL;
  recording->command_count = 0;
  recording->next_command_index = 0;
  recording->staging_length = 0;
}

iree_status_t iree_hal_metal_recording_reset(iree_hal_metal_recording_t* recording) {
  iree_arena_reset(&recording->arena);
  recording->head = recording->tail = NULL;
  recording->command_count = 0;
  recording->next_command_index = 0;
  recording->staging_length = 0;
  recording->pending_barrier = false;
  iree_atomic_store(&recording->journal_described, 0, iree_memory_order_relaxed);
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_recording_retain(iree_hal_metal_recording_t* recording,
                                                     const void* resource) {
  if (!recording->resource_set || !resource) {
    return iree_ok_status();
  }
  return iree_hal_resource_set_insert(recording->resource_set, 1, &resource);
}

static iree_status_t iree_hal_metal_recording_append(iree_hal_metal_recording_t* recording,
                                                     iree_hal_metal_command_type_t type,
                                                     iree_hal_metal_command_t** out_command) {
  iree_hal_metal_command_t* command = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(&recording->arena, sizeof(*command), (void**)&command));
  memset(command, 0, sizeof(*command));
  command->type = type;
  command->barrier_before = recording->pending_barrier;
  command->barrier_index = recording->pending_barrier_index;
  command->command_index = recording->next_command_index++;
  recording->pending_barrier = false;
  if (recording->tail) {
    recording->tail->next = command;
  } else {
    recording->head = command;
  }
  recording->tail = command;
  ++recording->command_count;
  *out_command = command;
  return iree_ok_status();
}

static iree_host_size_t iree_hal_metal_recording_reserve_staging(
    iree_hal_metal_recording_t* recording, iree_host_size_t length, iree_host_size_t alignment) {
  const iree_host_size_t offset = iree_host_align(recording->staging_length, alignment);
  recording->staging_length = offset + length;
  return offset;
}

void iree_hal_metal_recording_barrier(iree_hal_metal_recording_t* recording) {
  const uint32_t barrier_index = recording->next_command_index++;
  if (recording->command_count) {
    recording->pending_barrier = true;
    recording->pending_barrier_index = barrier_index;
  }
}

iree_status_t iree_hal_metal_recording_fill(iree_hal_metal_recording_t* recording,
                                            iree_hal_buffer_ref_t target_ref, const void* pattern,
                                            iree_host_size_t pattern_length,
                                            const iree_hal_fill_region_t* region) {
  if (pattern_length != 1 && pattern_length != 2 && pattern_length != 4) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "fill pattern length %" PRIhsz " must be 1, 2, or 4 bytes",
                            pattern_length);
  }
  IREE_RETURN_IF_ERROR(iree_hal_metal_recording_retain(recording, target_ref.buffer));
  iree_hal_metal_command_t* command = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_metal_recording_append(recording, IREE_HAL_METAL_COMMAND_FILL, &command));
  command->fill.target_ref = target_ref;
  command->fill.region = *region;
  command->fill.pattern = iree_hal_metal_replicate_pattern(pattern, pattern_length);
  command->fill.pattern_length = (uint32_t)pattern_length;
  return iree_ok_status();
}

iree_status_t iree_hal_metal_recording_update(iree_hal_metal_recording_t* recording,
                                              const void* source_buffer,
                                              iree_host_size_t source_offset,
                                              iree_hal_buffer_ref_t target_ref,
                                              const iree_hal_transfer_region_t* region) {
  const uint64_t length = iree_hal_transfer_region_length(region);
  if (length > IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "update length exceeds the host address space");
  }
  IREE_RETURN_IF_ERROR(iree_hal_metal_recording_retain(recording, target_ref.buffer));
  uint8_t* data = NULL;
  if (length) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(&recording->arena, (iree_host_size_t)length, (void**)&data));
    iree_hal_transfer_gather_host((const uint8_t*)source_buffer + source_offset, region, 0,
                                  (iree_host_size_t)length, data);
  }
  iree_hal_metal_command_t* command = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_metal_recording_append(recording, IREE_HAL_METAL_COMMAND_UPDATE, &command));
  command->update.target_ref = target_ref;
  command->update.region = *region;
  command->update.region.source_strides.row_stride = region->row_length;
  command->update.region.source_strides.slice_stride = region->row_length * region->row_count;
  command->update.data = data;
  command->update.length = (iree_host_size_t)length;
  command->update.staging_offset =
      iree_hal_metal_recording_reserve_staging(recording, (iree_host_size_t)length, 16);
  return iree_ok_status();
}

iree_status_t iree_hal_metal_recording_copy(iree_hal_metal_recording_t* recording,
                                            iree_hal_buffer_ref_t source_ref,
                                            iree_hal_buffer_ref_t target_ref,
                                            const iree_hal_transfer_region_t* region) {
  IREE_RETURN_IF_ERROR(iree_hal_metal_recording_retain(recording, source_ref.buffer));
  IREE_RETURN_IF_ERROR(iree_hal_metal_recording_retain(recording, target_ref.buffer));
  iree_hal_metal_command_t* command = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_metal_recording_append(recording, IREE_HAL_METAL_COMMAND_COPY, &command));
  command->copy.source_ref = source_ref;
  command->copy.target_ref = target_ref;
  command->copy.region = *region;
  return iree_ok_status();
}

iree_status_t iree_hal_metal_validate_dispatch(const iree_hal_dispatch_config_t* config,
                                               iree_hal_dispatch_flags_t flags) {
  if (iree_hal_dispatch_uses_indirect_arguments(flags) ||
      iree_any_bit_set(flags, IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS)) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "Metal dispatch custom dispatch arguments are unsupported");
  }
  if (iree_any_bit_set(flags, IREE_HAL_DISPATCH_FLAG_COOPERATIVE)) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED, "Metal cooperative dispatch is unsupported");
  }
  if (iree_any_bit_set(flags, IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT)) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "Metal exact work-item dispatch is unsupported");
  }
  if (config->dynamic_workgroup_local_memory != 0) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "Metal dispatch dynamic workgroup local memory is unsupported");
  }
  const iree_hal_dispatch_flags_t indirect_parameter_flags =
      flags & (IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS |
               IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_PARAMETERS);
  if (indirect_parameter_flags == (IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS |
                                   IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_PARAMETERS)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal dispatch cannot use both static and dynamic indirect workgroup "
                            "parameters");
  }
  return iree_ok_status();
}

iree_status_t iree_hal_metal_recording_dispatch(iree_hal_metal_recording_t* recording,
                                                iree_hal_executable_t* executable,
                                                iree_hal_executable_function_t function,
                                                const iree_hal_dispatch_config_t* config,
                                                iree_const_byte_span_t constants,
                                                iree_hal_buffer_ref_list_t bindings,
                                                iree_hal_dispatch_flags_t flags) {
  IREE_RETURN_IF_ERROR(iree_hal_metal_validate_dispatch(config, flags));
  if (!iree_hal_metal_executable_isa(executable)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "executable was not created by the Metal driver");
  }
  if (iree_hal_dispatch_is_statically_empty(*config, flags)) {
    ++recording->next_command_index;
    return iree_ok_status();
  }
  const iree_hal_metal_pipeline_t* pipeline = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_metal_executable_lookup_pipeline(executable, function, &pipeline));
  const iree_hal_metal_export_metadata_t* metadata = pipeline->metadata;

  if (constants.data_length != metadata->constant_byte_length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal export '%.*s' expects %u constant bytes but %" PRIhsz
                            " were provided",
                            (int)metadata->name.size, metadata->name.data,
                            metadata->constant_byte_length, constants.data_length);
  }
  if (pipeline->push_block_length > IREE_HAL_METAL_MAX_PUSH_BLOCK_LENGTH) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "Metal export '%.*s' push block of %u bytes exceeds %u",
                            (int)metadata->name.size, metadata->name.data,
                            pipeline->push_block_length, IREE_HAL_METAL_MAX_PUSH_BLOCK_LENGTH);
  }
  uint32_t binding_count = (uint32_t)bindings.count;
  if (metadata->binding_count_known) {
    if (bindings.count < metadata->binding_count) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal export '%.*s' requires %u bindings but %" PRIhsz " were provided",
          (int)metadata->name.size, metadata->name.data, metadata->binding_count, bindings.count);
    }
    binding_count = metadata->binding_count;
  }

  const bool has_workgroup_size =
      config->workgroup_size[0] || config->workgroup_size[1] || config->workgroup_size[2];
  if (pipeline->workgroup_storage_pool && has_workgroup_size &&
      (uint64_t)config->workgroup_size[0] * config->workgroup_size[1] * config->workgroup_size[2] <
          (uint64_t)metadata->workgroup_size[0] * metadata->workgroup_size[1] *
              metadata->workgroup_size[2]) {
    // More threadgroups of a smaller size could be resident than the pool
    // has slots.
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "Metal export '%.*s' sizes its workgroup storage pool for its "
                            "declared workgroup size and cannot dispatch smaller workgroups",
                            (int)metadata->name.size, metadata->name.data);
  }

  IREE_RETURN_IF_ERROR(iree_hal_metal_recording_retain(recording, executable));
  for (uint32_t i = 0; i < binding_count; ++i) {
    IREE_RETURN_IF_ERROR(iree_hal_metal_recording_retain(recording, bindings.values[i].buffer));
  }
  IREE_RETURN_IF_ERROR(
      iree_hal_metal_recording_retain(recording, config->workgroup_count_ref.buffer));

  uint8_t* constants_copy = NULL;
  if (constants.data_length) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(&recording->arena, constants.data_length, (void**)&constants_copy));
    memcpy(constants_copy, constants.data, constants.data_length);
  }
  iree_hal_buffer_ref_t* bindings_copy = NULL;
  if (binding_count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(&recording->arena, binding_count,
                                                   sizeof(*bindings_copy), (void**)&bindings_copy));
    memcpy(bindings_copy, bindings.values, binding_count * sizeof(*bindings_copy));
  }

  iree_hal_metal_command_t* command = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_metal_recording_append(recording, IREE_HAL_METAL_COMMAND_DISPATCH, &command));
  command->dispatch.pipeline = pipeline;
  command->dispatch.executable = executable;
  command->dispatch.function_ordinal = iree_hal_executable_function_index(function);
  for (int i = 0; i < 3; ++i) {
    command->dispatch.workgroup_size[i] =
        has_workgroup_size ? config->workgroup_size[i] : metadata->workgroup_size[i];
    command->dispatch.workgroup_count[i] = config->workgroup_count[i];
  }
  command->dispatch.workgroup_count_ref = config->workgroup_count_ref;
  command->dispatch.flags = flags;
  command->dispatch.constants = constants_copy;
  command->dispatch.constants_length = (uint32_t)constants.data_length;
  command->dispatch.bindings = bindings_copy;
  command->dispatch.binding_count = binding_count;
  command->dispatch.staging_offset = iree_hal_metal_recording_reserve_staging(
      recording, binding_count * sizeof(uint64_t), sizeof(uint64_t));
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Replay
//===----------------------------------------------------------------------===//

typedef struct iree_hal_metal_resolved_ref_t {
  id<MTLBuffer> buffer;
  uint64_t offset;
  uint64_t length;
  uint64_t address;
} iree_hal_metal_resolved_ref_t;

static iree_status_t iree_hal_metal_resolve_ref(const iree_hal_metal_resolver_t* resolver,
                                                iree_hal_buffer_ref_t ref,
                                                iree_hal_metal_resolved_ref_t* out_ref) {
  iree_hal_buffer_t* buffer = ref.buffer;
  iree_device_size_t offset = ref.offset;
  iree_device_size_t length = ref.length;
  if (!buffer) {
    if (ref.buffer_slot >= resolver->binding_table.count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "binding slot %u exceeds binding table size %" PRIhsz,
                              (uint32_t)ref.buffer_slot, resolver->binding_table.count);
    }
    const iree_hal_buffer_binding_t* binding = &resolver->binding_table.bindings[ref.buffer_slot];
    if (!binding->buffer) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "binding slot %u has no buffer",
                              (uint32_t)ref.buffer_slot);
    }
    buffer = binding->buffer;
    offset = binding->offset + ref.offset;
    if (ref.length == IREE_HAL_WHOLE_BUFFER && binding->length != IREE_HAL_WHOLE_BUFFER) {
      if (ref.offset > binding->length) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "reference offset exceeds binding length");
      }
      length = binding->length - ref.offset;
    }
  }
  iree_byte_span_t span = iree_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_hal_buffer_native_host_span(buffer, offset, length, &span));
  iree_status_t status = iree_hal_metal_slab_provider_resolve(
      resolver->slab_provider, span.data, span.data_length, &out_ref->buffer, &out_ref->offset);
  if (!iree_status_is_ok(status) && resolver->transient_buffers) {
    // Apple GPUs share the process address space with the CPU: host memory
    // outside every Metal slab is wrapped in place for this submission. The
    // referencing HAL buffer keeps the pages mapped until the operation
    // completes.
    const uintptr_t page_size = (uintptr_t)getpagesize();
    const uintptr_t begin = (uintptr_t)span.data & ~(page_size - 1);
    const uintptr_t end =
        ((uintptr_t)span.data + iree_max(span.data_length, (iree_host_size_t)1) + page_size - 1) &
        ~(page_size - 1);
    id<MTLBuffer> wrapped = [resolver->device newBufferWithBytesNoCopy:(void*)begin
                                                                length:(NSUInteger)(end - begin)
                                                               options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                           deallocator:nil];
    if (wrapped) {
      iree_status_free(status);
      status = iree_ok_status();
      [resolver->transient_buffers addObject:wrapped];
      [wrapped release];
      [resolver->encoder useResource:wrapped usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      out_ref->buffer = wrapped;
      out_ref->offset = (uintptr_t)span.data - begin;
    }
  }
  if (!iree_status_is_ok(status)) {
    return iree_status_annotate_f(
        status, "buffer %p (memory type 0x%x, usage 0x%x, allocation %" PRIu64 " bytes, %s slot %u)",
        (void*)buffer, (uint32_t)iree_hal_buffer_memory_type(buffer),
        (uint32_t)iree_hal_buffer_allowed_usage(buffer),
        (uint64_t)iree_hal_buffer_allocation_size(buffer), ref.buffer ? "direct" : "binding table",
        (uint32_t)ref.buffer_slot);
  }
  out_ref->length = span.data_length;
  out_ref->address = out_ref->buffer.gpuAddress + out_ref->offset;
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_encode_dispatch(const iree_hal_metal_command_t* command,
                                                    const iree_hal_metal_resolver_t* resolver,
                                                    id<MTLComputeCommandEncoder> encoder,
                                                    id<MTLBuffer> staging,
                                                    uint64_t staging_offset) {
  const iree_hal_metal_pipeline_t* pipeline = command->dispatch.pipeline;
  const iree_hal_metal_export_metadata_t* metadata = pipeline->metadata;

  // Publish the binding table: one GPU address per binding.
  const uint64_t table_offset = staging_offset + command->dispatch.staging_offset;
  uint64_t* table = (uint64_t*)((uint8_t*)staging.contents + table_offset);
  for (uint32_t i = 0; i < command->dispatch.binding_count; ++i) {
    iree_hal_metal_resolved_ref_t resolved;
    IREE_RETURN_IF_ERROR(
        iree_hal_metal_resolve_ref(resolver, command->dispatch.bindings[i], &resolved),
        "binding %u of export '%.*s'", i, (int)metadata->name.size, metadata->name.data);
    if (i < metadata->binding_requirement_count) {
      const iree_hal_metal_bda_binding_requirement_t* requirement =
          &metadata->binding_requirements[i];
      if ((resolved.address % requirement->minimum_alignment) != 0 ||
          resolved.length < requirement->minimum_length) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "binding %u of export '%.*s' violates its alignment %u / minimum "
                                "length %" PRIu64 " requirement",
                                i, (int)metadata->name.size, metadata->name.data,
                                requirement->minimum_alignment, requirement->minimum_length);
      }
    }
    table[i] = resolved.address;
  }

  uint8_t push_block[IREE_HAL_METAL_MAX_PUSH_BLOCK_LENGTH];
  memset(push_block, 0, pipeline->push_block_length);
  const iree_hal_metal_bda_root_v1_t root = {
      .binding_table_address =
          command->dispatch.binding_count ? staging.gpuAddress + table_offset : 0,
  };
  memcpy(push_block + metadata->root_offset, &root, sizeof(root));
  if (pipeline->workgroup_storage_pool) {
    memcpy(push_block + metadata->workgroup_storage_offset,
           &pipeline->workgroup_storage_pool_descriptor,
           sizeof(pipeline->workgroup_storage_pool_descriptor));
  }
  if (command->dispatch.constants_length) {
    memcpy(push_block + metadata->constant_offset, command->dispatch.constants,
           command->dispatch.constants_length);
  }

  [encoder setComputePipelineState:pipeline->pipeline_state];
  [encoder setBytes:push_block length:pipeline->push_block_length atIndex:0];
  const MTLSize threads_per_group =
      MTLSizeMake(command->dispatch.workgroup_size[0], command->dispatch.workgroup_size[1],
                  command->dispatch.workgroup_size[2]);
  if (iree_hal_dispatch_uses_indirect_parameters(command->dispatch.flags)) {
    iree_hal_buffer_ref_t count_ref = command->dispatch.workgroup_count_ref;
    if (count_ref.length == IREE_HAL_WHOLE_BUFFER) {
      count_ref.length = sizeof(uint32_t) * 3;
    }
    iree_hal_metal_resolved_ref_t resolved;
    IREE_RETURN_IF_ERROR(iree_hal_metal_resolve_ref(resolver, count_ref, &resolved));
    [encoder dispatchThreadgroupsWithIndirectBuffer:resolved.buffer
                               indirectBufferOffset:(NSUInteger)resolved.offset
                              threadsPerThreadgroup:threads_per_group];
  } else {
    [encoder dispatchThreadgroups:MTLSizeMake(command->dispatch.workgroup_count[0],
                                              command->dispatch.workgroup_count[1],
                                              command->dispatch.workgroup_count[2])
            threadsPerThreadgroup:threads_per_group];
  }
  return iree_ok_status();
}

static iree_string_view_t iree_hal_metal_command_name(const iree_hal_metal_command_t* command) {
  switch (command->type) {
    case IREE_HAL_METAL_COMMAND_FILL:
      return IREE_SV("@fill");
    case IREE_HAL_METAL_COMMAND_UPDATE:
      return IREE_SV("@update");
    case IREE_HAL_METAL_COMMAND_COPY:
      return IREE_SV("@copy");
    case IREE_HAL_METAL_COMMAND_DISPATCH:
      return command->dispatch.pipeline->metadata->name;
  }
  return iree_string_view_empty();
}

static iree_status_t iree_hal_metal_encode_command(const iree_hal_metal_command_t* command,
                                                   const iree_hal_metal_resolver_t* resolver,
                                                   const iree_hal_metal_builtins_t* builtins,
                                                   id<MTLComputeCommandEncoder> encoder,
                                                   id<MTLBuffer> staging, uint64_t staging_offset);

// Encodes |command|, wrapped in a debug group named after it when requested.
static iree_status_t iree_hal_metal_encode_command_grouped(
    const iree_hal_metal_command_t* command, const iree_hal_metal_resolver_t* resolver,
    const iree_hal_metal_builtins_t* builtins, id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> staging, uint64_t staging_offset, bool debug_groups) {
  if (!debug_groups) {
    return iree_hal_metal_encode_command(command, resolver, builtins, encoder, staging,
                                         staging_offset);
  }
  const iree_string_view_t name = iree_hal_metal_command_name(command);
  NSString* label = [[NSString alloc] initWithBytes:name.data
                                             length:name.size
                                           encoding:NSUTF8StringEncoding];
  [encoder pushDebugGroup:label ? label : @"loom"];
  [label release];
  iree_status_t status =
      iree_hal_metal_encode_command(command, resolver, builtins, encoder, staging, staging_offset);
  [encoder popDebugGroup];
  return status;
}

iree_status_t iree_hal_metal_recording_encode(const iree_hal_metal_recording_t* recording,
                                              const iree_hal_metal_resolver_t* resolver,
                                              const iree_hal_metal_builtins_t* builtins,
                                              id<MTLComputeCommandEncoder> encoder,
                                              id<MTLBuffer> staging, uint64_t staging_offset,
                                              iree_hal_metal_recording_encode_flags_t flags) {
  const bool debug_groups =
      iree_any_bit_set(flags, IREE_HAL_METAL_RECORDING_ENCODE_FLAG_DEBUG_GROUPS);
  for (const iree_hal_metal_command_t* command = recording->head; command;
       command = command->next) {
    if (command->barrier_before) {
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    IREE_RETURN_IF_ERROR(iree_hal_metal_encode_command_grouped(
        command, resolver, builtins, encoder, staging, staging_offset, debug_groups));
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Profiled replay
//===----------------------------------------------------------------------===//

uint32_t iree_hal_metal_recording_count_stages(const iree_hal_metal_recording_t* recording,
                                               iree_hal_metal_profile_stage_mode_t mode) {
  uint32_t stage_count = 0;
  for (const iree_hal_metal_command_t* command = recording->head; command;
       command = command->next) {
    if (iree_hal_metal_profile_starts_stage(mode, command == recording->head,
                                            command->barrier_before)) {
      ++stage_count;
    }
  }
  return stage_count;
}

// Adds |command| to |stage|; the first dispatch names the stage.
static void iree_hal_metal_profile_stage_add_command(const iree_hal_metal_command_t* command,
                                                     iree_hal_metal_profile_stage_t* stage) {
  ++stage->command_count;
  if (command->type != IREE_HAL_METAL_COMMAND_DISPATCH) {
    return;
  }
  if (stage->dispatch_count++ != 0) {
    return;
  }
  stage->executable_id = iree_hal_metal_executable_profile_id(command->dispatch.executable);
  stage->function_ordinal = command->dispatch.function_ordinal;
  stage->function_name = command->dispatch.pipeline->metadata->name;
  const bool indirect = iree_hal_dispatch_uses_indirect_parameters(command->dispatch.flags);
  stage->flags = indirect ? IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_INDIRECT_PARAMETERS
                          : IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_NONE;
  for (int i = 0; i < 3; ++i) {
    stage->workgroup_count[i] = indirect ? 0 : command->dispatch.workgroup_count[i];
    stage->workgroup_size[i] = command->dispatch.workgroup_size[i];
  }
}

iree_status_t iree_hal_metal_recording_encode_stages(
    const iree_hal_metal_recording_t* recording, const iree_hal_metal_resolver_t* resolver,
    const iree_hal_metal_builtins_t* builtins, id<MTLBuffer> staging, uint64_t staging_offset,
    iree_hal_metal_recording_encode_flags_t flags,
    const iree_hal_metal_recording_stage_params_t* params, iree_host_size_t stage_capacity,
    iree_hal_metal_profile_stage_t* stages, iree_host_size_t* out_stage_count) {
  *out_stage_count = 0;
  const bool debug_groups =
      iree_any_bit_set(flags, IREE_HAL_METAL_RECORDING_ENCODE_FLAG_DEBUG_GROUPS);
  iree_hal_metal_resolver_t stage_resolver = *resolver;
  id<MTLComputeCommandEncoder> encoder = nil;
  iree_host_size_t stage_count = 0;
  iree_status_t status = iree_ok_status();
  for (const iree_hal_metal_command_t* command = recording->head;
       command && iree_status_is_ok(status); command = command->next) {
    if (iree_hal_metal_profile_starts_stage(params->mode, command == recording->head,
                                            command->barrier_before)) {
      if (IREE_UNLIKELY(stage_count >= stage_capacity)) {
        status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                  "Metal profiled recording has more stages than planned");
        break;
      }
      if (encoder) {
        // Every buffer is untracked, so Metal orders nothing between encoders
        // on its own. A command-buffer event carries the barrier the new stage
        // replaces: work after encodeWaitForEvent does not begin until every
        // command before the matching signal has completed. The caller keeps
        // the event alive until completion; Metal does not retain it.
        [encoder endEncoding];
        [params->command_buffer encodeSignalEvent:params->event value:stage_count];
        [params->command_buffer encodeWaitForEvent:params->event value:stage_count];
      }
      const iree_hal_metal_profile_sample_location_t location =
          iree_hal_metal_profile_stage_samples((uint32_t)stage_count,
                                               IREE_HAL_METAL_PROFILE_SAMPLES_PER_BUFFER);
      MTLComputePassDescriptor* descriptor = [MTLComputePassDescriptor computePassDescriptor];
      descriptor.dispatchType = MTLDispatchTypeConcurrent;
      MTLComputePassSampleBufferAttachmentDescriptor* attachment =
          descriptor.sampleBufferAttachments[0];
      attachment.sampleBuffer = params->sample_buffers[location.buffer_index];
      attachment.startOfEncoderSampleIndex = location.start_sample;
      attachment.endOfEncoderSampleIndex = location.end_sample;
      encoder = [params->command_buffer computeCommandEncoderWithDescriptor:descriptor];
      if (!encoder) {
        status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                  "Metal failed to create a profiled compute encoder");
        break;
      }
      if (params->label) {
        encoder.label = params->label;
      }
      if (staging) {
        [encoder useResource:staging usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      }
      stage_resolver.encoder = encoder;
      stages[stage_count] = iree_hal_metal_profile_stage_default();
      stages[stage_count].command_index = command->command_index;
      ++stage_count;
    }
    iree_hal_metal_profile_stage_add_command(command, &stages[stage_count - 1]);
    status = iree_hal_metal_encode_command_grouped(command, &stage_resolver, builtins, encoder,
                                                   staging, staging_offset, debug_groups);
  }
  if (encoder) {
    [encoder endEncoding];
  }
  *out_stage_count = stage_count;
  return status;
}

//===----------------------------------------------------------------------===//
// Profile metadata
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_metal_recording_record_profile_executables(
    const iree_hal_metal_recording_t* recording, iree_hal_metal_profile_recorder_t* recorder) {
  const iree_hal_executable_t* previous = NULL;
  for (const iree_hal_metal_command_t* command = recording->head; command;
       command = command->next) {
    if (command->type != IREE_HAL_METAL_COMMAND_DISPATCH ||
        command->dispatch.executable == previous) {
      continue;
    }
    previous = command->dispatch.executable;
    IREE_RETURN_IF_ERROR(iree_hal_metal_profile_recorder_record_executable(
        recorder, command->dispatch.executable,
        iree_hal_metal_executable_profile_id(command->dispatch.executable)));
  }
  return iree_ok_status();
}

static iree_hal_profile_command_operation_flags_t iree_hal_metal_profile_binding_flags(
    const iree_hal_buffer_ref_t* refs, iree_host_size_t count) {
  iree_hal_profile_command_operation_flags_t flags = IREE_HAL_PROFILE_COMMAND_OPERATION_FLAG_NONE;
  for (iree_host_size_t i = 0; i < count; ++i) {
    flags |= refs[i].buffer ? IREE_HAL_PROFILE_COMMAND_OPERATION_FLAG_STATIC_BINDINGS
                            : IREE_HAL_PROFILE_COMMAND_OPERATION_FLAG_DYNAMIC_BINDINGS;
  }
  return flags;
}

static void iree_hal_metal_profile_operation_from_command(
    const iree_hal_metal_command_t* command, uint64_t command_buffer_id,
    iree_hal_profile_command_operation_record_t* out_record) {
  iree_hal_profile_command_operation_record_t record =
      iree_hal_profile_command_operation_record_default();
  record.command_index = command->command_index;
  record.command_buffer_id = command_buffer_id;
  switch (command->type) {
    case IREE_HAL_METAL_COMMAND_FILL: {
      record.type = IREE_HAL_PROFILE_COMMAND_OPERATION_TYPE_FILL;
      record.flags = iree_hal_metal_profile_binding_flags(&command->fill.target_ref, 1);
      record.target_offset = command->fill.target_ref.offset;
      record.length = command->fill.region.row_length == IREE_HAL_WHOLE_BUFFER
                          ? 0
                          : command->fill.region.row_length * command->fill.region.row_count *
                                command->fill.region.slice_count;
      break;
    }
    case IREE_HAL_METAL_COMMAND_UPDATE: {
      record.type = IREE_HAL_PROFILE_COMMAND_OPERATION_TYPE_UPDATE;
      record.flags = iree_hal_metal_profile_binding_flags(&command->update.target_ref, 1);
      record.target_offset = command->update.target_ref.offset;
      record.length = command->update.length;
      break;
    }
    case IREE_HAL_METAL_COMMAND_COPY: {
      record.type = IREE_HAL_PROFILE_COMMAND_OPERATION_TYPE_COPY;
      const iree_hal_buffer_ref_t refs[2] = {command->copy.source_ref, command->copy.target_ref};
      record.flags = iree_hal_metal_profile_binding_flags(refs, 2);
      record.source_offset = command->copy.source_ref.offset;
      record.target_offset = command->copy.target_ref.offset;
      record.length = iree_hal_transfer_region_length(&command->copy.region);
      break;
    }
    case IREE_HAL_METAL_COMMAND_DISPATCH: {
      record.type = IREE_HAL_PROFILE_COMMAND_OPERATION_TYPE_DISPATCH;
      record.flags = iree_hal_metal_profile_binding_flags(command->dispatch.bindings,
                                                          command->dispatch.binding_count);
      const bool indirect = iree_hal_dispatch_uses_indirect_parameters(command->dispatch.flags);
      if (indirect) {
        record.flags |= IREE_HAL_PROFILE_COMMAND_OPERATION_FLAG_INDIRECT_PARAMETERS;
      }
      record.executable_id = iree_hal_metal_executable_profile_id(command->dispatch.executable);
      record.function_ordinal = command->dispatch.function_ordinal;
      record.binding_count = command->dispatch.binding_count;
      for (int i = 0; i < 3; ++i) {
        record.workgroup_count[i] = indirect ? 0 : command->dispatch.workgroup_count[i];
        record.workgroup_size[i] = command->dispatch.workgroup_size[i];
      }
      break;
    }
  }
  *out_record = record;
}

iree_status_t iree_hal_metal_recording_profile_operations(
    const iree_hal_metal_recording_t* recording, uint64_t command_buffer_id,
    iree_allocator_t host_allocator, iree_host_size_t* out_operation_count,
    iree_hal_profile_command_operation_record_t** out_operations) {
  *out_operation_count = 0;
  *out_operations = NULL;
  // One record per command plus one per barrier folded into a command.
  iree_host_size_t capacity = 0;
  for (const iree_hal_metal_command_t* command = recording->head; command;
       command = command->next) {
    capacity += command->barrier_before ? 2 : 1;
  }
  if (!capacity) {
    return iree_ok_status();
  }
  iree_hal_profile_command_operation_record_t* operations = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(host_allocator, capacity, sizeof(*operations),
                                                   (void**)&operations));
  iree_host_size_t count = 0;
  for (const iree_hal_metal_command_t* command = recording->head; command;
       command = command->next) {
    if (command->barrier_before) {
      // The recording folds barriers into the command after them; consecutive
      // barriers collapse into the last one.
      iree_hal_profile_command_operation_record_t barrier =
          iree_hal_profile_command_operation_record_default();
      barrier.type = IREE_HAL_PROFILE_COMMAND_OPERATION_TYPE_BARRIER;
      barrier.flags = IREE_HAL_PROFILE_COMMAND_OPERATION_FLAG_EXECUTION_BARRIER;
      barrier.command_index = command->barrier_index;
      barrier.command_buffer_id = command_buffer_id;
      operations[count++] = barrier;
    }
    iree_hal_metal_profile_operation_from_command(command, command_buffer_id,
                                                  &operations[count++]);
  }
  *out_operation_count = count;
  *out_operations = operations;
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_encode_command(const iree_hal_metal_command_t* command,
                                                   const iree_hal_metal_resolver_t* resolver,
                                                   const iree_hal_metal_builtins_t* builtins,
                                                   id<MTLComputeCommandEncoder> encoder,
                                                   id<MTLBuffer> staging, uint64_t staging_offset) {
  switch (command->type) {
    case IREE_HAL_METAL_COMMAND_FILL: {
      iree_hal_metal_resolved_ref_t target;
      IREE_RETURN_IF_ERROR(iree_hal_metal_resolve_ref(resolver, command->fill.target_ref, &target));
      iree_hal_fill_region_t region = command->fill.region;
      if (region.row_length == IREE_HAL_WHOLE_BUFFER) {
        region.row_length = target.length;
        region.row_count = 1;
        region.slice_count = 1;
      }
      if (!iree_hal_transfer_range_fits(0, region.row_length, region.row_count, region.slice_count,
                                        &region.target_strides, target.length)) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "fill region exceeds its target range");
      }
      iree_hal_metal_builtins_encode_fill(builtins, encoder, target.address, &region,
                                          command->fill.pattern, command->fill.pattern_length);
      break;
    }
    case IREE_HAL_METAL_COMMAND_UPDATE: {
      if (!command->update.length) {
        break;
      }
      iree_hal_metal_resolved_ref_t target;
      IREE_RETURN_IF_ERROR(
          iree_hal_metal_resolve_ref(resolver, command->update.target_ref, &target));
      if (!iree_hal_transfer_range_fits(0, command->update.region.row_length,
                                        command->update.region.row_count,
                                        command->update.region.slice_count,
                                        &command->update.region.target_strides, target.length)) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "update region exceeds its target range");
      }
      const uint64_t data_offset = staging_offset + command->update.staging_offset;
      memcpy((uint8_t*)staging.contents + data_offset, command->update.data,
             command->update.length);
      iree_hal_metal_builtins_encode_copy(builtins, encoder, staging.gpuAddress + data_offset,
                                          target.address, &command->update.region);
      break;
    }
    case IREE_HAL_METAL_COMMAND_COPY: {
      iree_hal_metal_resolved_ref_t source;
      iree_hal_metal_resolved_ref_t target;
      IREE_RETURN_IF_ERROR(iree_hal_metal_resolve_ref(resolver, command->copy.source_ref, &source));
      IREE_RETURN_IF_ERROR(iree_hal_metal_resolve_ref(resolver, command->copy.target_ref, &target));
      iree_hal_transfer_region_t region = command->copy.region;
      if (region.row_length == IREE_HAL_WHOLE_BUFFER) {
        if (source.length != target.length) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "recorded copy remaining ranges differ");
        }
        region.row_length = target.length;
        region.row_count = 1;
        region.slice_count = 1;
        region.source_strides = (iree_hal_transfer_strides_t){target.length, target.length};
        region.target_strides = region.source_strides;
      }
      if (!iree_hal_transfer_range_fits(0, region.row_length, region.row_count, region.slice_count,
                                        &region.source_strides, source.length) ||
          !iree_hal_transfer_range_fits(0, region.row_length, region.row_count, region.slice_count,
                                        &region.target_strides, target.length)) {
        return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "copy region exceeds its buffer ranges");
      }
      iree_hal_metal_builtins_encode_copy(builtins, encoder, source.address, target.address,
                                          &region);
      break;
    }
    case IREE_HAL_METAL_COMMAND_DISPATCH: {
      IREE_RETURN_IF_ERROR(
          iree_hal_metal_encode_dispatch(command, resolver, encoder, staging, staging_offset));
      break;
    }
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Journal summary
//===----------------------------------------------------------------------===//

// Returns the byte length |ref| binds without resolving it to a GPU address.
static uint64_t iree_hal_metal_bound_length(iree_hal_buffer_ref_t ref,
                                            iree_hal_buffer_binding_table_t binding_table) {
  iree_hal_buffer_t* buffer = ref.buffer;
  iree_device_size_t offset = ref.offset;
  iree_device_size_t length = ref.length;
  if (!buffer) {
    if (ref.buffer_slot >= binding_table.count) {
      return 0;
    }
    const iree_hal_buffer_binding_t* binding = &binding_table.bindings[ref.buffer_slot];
    buffer = binding->buffer;
    offset += binding->offset;
    if (length == IREE_HAL_WHOLE_BUFFER && binding->length != IREE_HAL_WHOLE_BUFFER) {
      length = binding->length > ref.offset ? binding->length - ref.offset : 0;
    }
  }
  if (length != IREE_HAL_WHOLE_BUFFER) {
    return length;
  }
  if (!buffer) {
    return 0;
  }
  const iree_device_size_t byte_length = iree_hal_buffer_byte_length(buffer);
  return byte_length > offset ? byte_length - offset : 0;
}

iree_status_t iree_hal_metal_recording_journal_kernels(
    iree_hal_metal_recording_t* recording, iree_hal_metal_journal_t* journal,
    uint64_t sequence, iree_allocator_t host_allocator) {
  int32_t expected = 0;
  if (!iree_atomic_compare_exchange_strong(&recording->journal_described, &expected, 1,
                                           iree_memory_order_relaxed,
                                           iree_memory_order_relaxed)) {
    return iree_ok_status();
  }
  iree_host_size_t dispatch_count = 0;
  for (const iree_hal_metal_command_t* command = recording->head; command;
       command = command->next) {
    dispatch_count += command->type == IREE_HAL_METAL_COMMAND_DISPATCH;
  }
  if (!dispatch_count) {
    return iree_ok_status();
  }
  iree_hal_metal_journal_kernel_count_t* kernels = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, dispatch_count * sizeof(*kernels), (void**)&kernels));
  iree_host_size_t kernel_count = 0;
  for (const iree_hal_metal_command_t* command = recording->head; command;
       command = command->next) {
    if (command->type != IREE_HAL_METAL_COMMAND_DISPATCH) {
      continue;
    }
    const iree_string_view_t name = iree_hal_metal_command_name(command);
    iree_host_size_t i = 0;
    while (i < kernel_count && !iree_string_view_equal(kernels[i].name, name)) {
      ++i;
    }
    if (i == kernel_count) {
      kernels[kernel_count++] = (iree_hal_metal_journal_kernel_count_t){.name = name, .count = 0};
    }
    ++kernels[i].count;
  }
  iree_hal_metal_journal_record_kernels(journal, sequence, (uint32_t)dispatch_count, kernel_count,
                                        kernels);
  iree_allocator_free(host_allocator, kernels);
  return iree_ok_status();
}

void iree_hal_metal_recording_summarize(const iree_hal_metal_recording_t* recording,
                                        iree_hal_buffer_binding_table_t binding_table,
                                        iree_hal_metal_journal_submission_t* submission) {
  for (const iree_hal_metal_command_t* command = recording->head; command;
       command = command->next) {
    if (command->barrier_before) {
      ++submission->barrier_count;
    }
    switch (command->type) {
      case IREE_HAL_METAL_COMMAND_FILL:
        ++submission->fill_count;
        break;
      case IREE_HAL_METAL_COMMAND_UPDATE:
        ++submission->update_count;
        break;
      case IREE_HAL_METAL_COMMAND_COPY:
        ++submission->copy_count;
        break;
      case IREE_HAL_METAL_COMMAND_DISPATCH:
        iree_hal_metal_journal_submission_add_dispatch(
            submission, iree_hal_metal_command_name(command), command->dispatch.workgroup_count,
            command->dispatch.workgroup_size,
            iree_hal_dispatch_uses_indirect_parameters(command->dispatch.flags));
        for (uint32_t i = 0; i < command->dispatch.binding_count; ++i) {
          submission->bound_bytes +=
              iree_hal_metal_bound_length(command->dispatch.bindings[i], binding_table);
        }
        break;
    }
  }
}
