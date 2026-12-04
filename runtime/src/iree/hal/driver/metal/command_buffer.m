// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/command_buffer.h"

#include <string.h>

typedef struct iree_hal_metal_command_buffer_t {
  iree_hal_command_buffer_t base;
  iree_allocator_t host_allocator;
  // Recorded commands replayed at each execution.
  iree_hal_metal_recording_t recording;
} iree_hal_metal_command_buffer_t;

static const iree_hal_command_buffer_vtable_t iree_hal_metal_command_buffer_vtable;

static iree_hal_metal_command_buffer_t* iree_hal_metal_command_buffer_cast(
    iree_hal_command_buffer_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_metal_command_buffer_vtable);
  return (iree_hal_metal_command_buffer_t*)base_value;
}

iree_status_t iree_hal_metal_command_buffer_create(iree_arena_block_pool_t* block_pool,
                                                   const iree_hal_queue_family_t* queue_family,
                                                   iree_hal_command_buffer_mode_t mode,
                                                   iree_hal_command_category_t command_categories,
                                                   iree_host_size_t binding_capacity,
                                                   iree_allocator_t host_allocator,
                                                   iree_hal_command_buffer_t** out_command_buffer) {
  IREE_ASSERT_ARGUMENT(block_pool);
  IREE_ASSERT_ARGUMENT(out_command_buffer);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_command_buffer = NULL;

  iree_hal_metal_command_buffer_t* command_buffer = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_allocator_malloc(host_allocator,
                            sizeof(*command_buffer) + iree_hal_command_buffer_validation_state_size(
                                                          mode, binding_capacity),
                            (void**)&command_buffer));
  iree_hal_command_buffer_initialize(queue_family, mode, command_categories, binding_capacity,
                                     (uint8_t*)command_buffer + sizeof(*command_buffer),
                                     &iree_hal_metal_command_buffer_vtable, &command_buffer->base);
  command_buffer->host_allocator = host_allocator;
  const bool retain_resources = !iree_any_bit_set(mode, IREE_HAL_COMMAND_BUFFER_MODE_UNRETAINED);
  iree_status_t status =
      iree_hal_metal_recording_initialize(block_pool, retain_resources, &command_buffer->recording);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(host_allocator, command_buffer);
    IREE_TRACE_ZONE_END(z0);
    return status;
  }
  *out_command_buffer = &command_buffer->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

bool iree_hal_metal_command_buffer_isa(iree_hal_command_buffer_t* command_buffer) {
  return iree_hal_resource_is(&command_buffer->resource, &iree_hal_metal_command_buffer_vtable);
}

const iree_hal_metal_recording_t* iree_hal_metal_command_buffer_recording(
    iree_hal_command_buffer_t* base_command_buffer) {
  return &iree_hal_metal_command_buffer_cast(base_command_buffer)->recording;
}

static void iree_hal_metal_command_buffer_destroy(iree_hal_command_buffer_t* base_command_buffer) {
  iree_hal_metal_command_buffer_t* command_buffer =
      iree_hal_metal_command_buffer_cast(base_command_buffer);
  iree_allocator_t host_allocator = command_buffer->host_allocator;
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_hal_metal_recording_deinitialize(&command_buffer->recording);
  iree_allocator_free(host_allocator, command_buffer);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_hal_metal_command_buffer_begin(
    iree_hal_command_buffer_t* base_command_buffer) {
  iree_hal_metal_command_buffer_t* command_buffer =
      iree_hal_metal_command_buffer_cast(base_command_buffer);
  return iree_hal_metal_recording_reset(&command_buffer->recording);
}

static iree_status_t iree_hal_metal_command_buffer_end(
    iree_hal_command_buffer_t* base_command_buffer) {
  iree_hal_metal_command_buffer_t* command_buffer =
      iree_hal_metal_command_buffer_cast(base_command_buffer);
  if (command_buffer->recording.resource_set) {
    iree_hal_resource_set_freeze(command_buffer->recording.resource_set);
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_command_buffer_begin_debug_group(
    iree_hal_command_buffer_t* base_command_buffer, iree_string_view_t label,
    iree_hal_label_color_t label_color, const iree_hal_label_location_t* location) {
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_command_buffer_end_debug_group(
    iree_hal_command_buffer_t* base_command_buffer) {
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_command_buffer_barrier(
    iree_hal_command_buffer_t* base_command_buffer, const iree_hal_barrier_t* barrier) {
  if (IREE_UNLIKELY(iree_hal_memory_effects_requires_resources(barrier->effects))) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "Metal command buffers do not support ranged queue transitions");
  }
  // Shared storage is coherent between host and device; a buffer-scope memory
  // barrier orders all prior device work against subsequent commands.
  iree_hal_metal_command_buffer_t* command_buffer =
      iree_hal_metal_command_buffer_cast(base_command_buffer);
  iree_hal_metal_recording_barrier(&command_buffer->recording);
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_command_buffer_atomic_wait(
    iree_hal_command_buffer_t* base_command_buffer, iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask, iree_hal_buffer_ref_t target_ref,
    iree_hal_atomic_wait_params_t params) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "Metal command buffers do not support atomic waits");
}

static iree_status_t iree_hal_metal_command_buffer_atomic_store(
    iree_hal_command_buffer_t* base_command_buffer, iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask, iree_hal_buffer_ref_t target_ref,
    iree_hal_atomic_store_params_t params) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "Metal command buffers do not support atomic stores");
}

static iree_status_t iree_hal_metal_command_buffer_atomic_rmw(
    iree_hal_command_buffer_t* base_command_buffer, iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask, iree_hal_buffer_ref_t target_ref,
    iree_hal_atomic_rmw_params_t params) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "Metal command buffers do not support atomic read-modify-write");
}

static iree_status_t iree_hal_metal_command_buffer_advise_buffer(
    iree_hal_command_buffer_t* base_command_buffer, iree_hal_buffer_ref_t buffer_ref,
    iree_hal_memory_advise_flags_t flags, uint64_t arg0, uint64_t arg1) {
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_command_buffer_fill_buffer(
    iree_hal_command_buffer_t* base_command_buffer, iree_hal_buffer_ref_t target_ref,
    const void* pattern, iree_host_size_t pattern_length, const iree_hal_fill_region_t* region,
    iree_hal_fill_flags_t flags) {
  iree_hal_metal_command_buffer_t* command_buffer =
      iree_hal_metal_command_buffer_cast(base_command_buffer);
  return iree_hal_metal_recording_fill(&command_buffer->recording, target_ref, pattern,
                                       pattern_length, region);
}

static iree_status_t iree_hal_metal_command_buffer_update_buffer(
    iree_hal_command_buffer_t* base_command_buffer, const void* source_buffer,
    iree_host_size_t source_offset, iree_hal_buffer_ref_t target_ref,
    const iree_hal_transfer_region_t* region, iree_hal_update_flags_t flags) {
  iree_hal_metal_command_buffer_t* command_buffer =
      iree_hal_metal_command_buffer_cast(base_command_buffer);
  return iree_hal_metal_recording_update(&command_buffer->recording, source_buffer, source_offset,
                                         target_ref, region);
}

static iree_status_t iree_hal_metal_command_buffer_copy_buffer(
    iree_hal_command_buffer_t* base_command_buffer, iree_hal_buffer_ref_t source_ref,
    iree_hal_buffer_ref_t target_ref, const iree_hal_transfer_region_t* region,
    iree_hal_copy_flags_t flags) {
  iree_hal_metal_command_buffer_t* command_buffer =
      iree_hal_metal_command_buffer_cast(base_command_buffer);
  return iree_hal_metal_recording_copy(&command_buffer->recording, source_ref, target_ref, region);
}

static iree_status_t iree_hal_metal_command_buffer_dispatch(
    iree_hal_command_buffer_t* base_command_buffer, iree_hal_executable_t* executable,
    iree_hal_executable_function_t function, const iree_hal_dispatch_config_t config,
    iree_const_byte_span_t constants, iree_hal_buffer_ref_list_t bindings,
    iree_hal_dispatch_flags_t flags) {
  iree_hal_metal_command_buffer_t* command_buffer =
      iree_hal_metal_command_buffer_cast(base_command_buffer);
  return iree_hal_metal_recording_dispatch(&command_buffer->recording, executable, function,
                                           &config, constants, bindings, flags);
}

static const iree_hal_command_buffer_vtable_t iree_hal_metal_command_buffer_vtable = {
    .destroy = iree_hal_metal_command_buffer_destroy,
    .begin = iree_hal_metal_command_buffer_begin,
    .end = iree_hal_metal_command_buffer_end,
    .begin_debug_group = iree_hal_metal_command_buffer_begin_debug_group,
    .end_debug_group = iree_hal_metal_command_buffer_end_debug_group,
    .barrier = iree_hal_metal_command_buffer_barrier,
    .timestamp = NULL,
    .atomic_wait = iree_hal_metal_command_buffer_atomic_wait,
    .atomic_store = iree_hal_metal_command_buffer_atomic_store,
    .atomic_rmw = iree_hal_metal_command_buffer_atomic_rmw,
    .advise_buffer = iree_hal_metal_command_buffer_advise_buffer,
    .fill_buffer = iree_hal_metal_command_buffer_fill_buffer,
    .update_buffer = iree_hal_metal_command_buffer_update_buffer,
    .copy_buffer = iree_hal_metal_command_buffer_copy_buffer,
    .dispatch = iree_hal_metal_command_buffer_dispatch,
};
