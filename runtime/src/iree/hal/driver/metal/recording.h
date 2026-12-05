// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_METAL_RECORDING_H_
#define IREE_HAL_DRIVER_METAL_RECORDING_H_

#import <Metal/Metal.h>

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/metal/builtins.h"
#include "iree/hal/driver/metal/journal.h"
#include "iree/hal/driver/metal/profile.h"
#include "iree/hal/utils/resource_set.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_hal_metal_command_t iree_hal_metal_command_t;

// A portable list of GPU commands recorded once and replayed into a single
// compute encoder per execution. Command buffers own one recording; queue
// operations build a transient recording per submission.
//
// Buffer references are kept symbolic (direct buffers or binding-table slots)
// and resolved to GPU addresses at replay, so one recording can execute with
// different binding tables.
typedef struct iree_hal_metal_recording_t {
  // Arena holding commands and captured update bytes.
  iree_arena_allocator_t arena;
  // Retains directly referenced buffers and executables. NULL when the owner
  // does not retain resources (unretained command buffers).
  iree_hal_resource_set_t* resource_set;
  // Singly linked command list in recording order.
  iree_hal_metal_command_t* head;
  iree_hal_metal_command_t* tail;
  iree_host_size_t command_count;
  // Bytes of per-execution staging memory needed for binding tables and update
  // payloads; each command records its offset.
  iree_host_size_t staging_length;
  // Set when a barrier was recorded since the last command; consumed by the
  // next command.
  bool pending_barrier;
  // Set once the journal has received this recording's kernel histogram.
  iree_atomic_int32_t journal_described;
  // HAL command index of the barrier behind |pending_barrier|.
  uint32_t pending_barrier_index;
  // HAL command index assigned to the next recording call.
  uint32_t next_command_index;
} iree_hal_metal_recording_t;

// Initializes an empty recording drawing storage from |block_pool|. When
// |retain_resources| is true referenced resources are retained.
iree_status_t iree_hal_metal_recording_initialize(
    iree_arena_block_pool_t* block_pool, bool retain_resources,
    iree_hal_metal_recording_t* out_recording);

// Releases all storage and retained resources.
void iree_hal_metal_recording_deinitialize(
    iree_hal_metal_recording_t* recording);

// Clears all commands for re-recording.
iree_status_t iree_hal_metal_recording_reset(
    iree_hal_metal_recording_t* recording);

// Recording entry points. All captured data is copied before returning.
void iree_hal_metal_recording_barrier(iree_hal_metal_recording_t* recording);

iree_status_t iree_hal_metal_recording_fill(
    iree_hal_metal_recording_t* recording, iree_hal_buffer_ref_t target_ref,
    const void* pattern, iree_host_size_t pattern_length,
    const iree_hal_fill_region_t* region);

iree_status_t iree_hal_metal_recording_update(
    iree_hal_metal_recording_t* recording, const void* source_buffer,
    iree_host_size_t source_offset, iree_hal_buffer_ref_t target_ref,
    const iree_hal_transfer_region_t* region);

iree_status_t iree_hal_metal_recording_copy(
    iree_hal_metal_recording_t* recording, iree_hal_buffer_ref_t source_ref,
    iree_hal_buffer_ref_t target_ref, const iree_hal_transfer_region_t* region);

iree_status_t iree_hal_metal_recording_dispatch(
    iree_hal_metal_recording_t* recording, iree_hal_executable_t* executable,
    iree_hal_executable_function_t function,
    const iree_hal_dispatch_config_t* config, iree_const_byte_span_t constants,
    iree_hal_buffer_ref_list_t bindings, iree_hal_dispatch_flags_t flags);

// Validates dispatch flags and geometry supported by the Metal driver.
iree_status_t iree_hal_metal_validate_dispatch(
    const iree_hal_dispatch_config_t* config, iree_hal_dispatch_flags_t flags);

// Resolves buffer references to the MTLBuffer backing them.
typedef struct iree_hal_metal_resolver_t {
  // Translates host addresses of buffer bindings to MTLBuffers.
  iree_hal_slab_provider_t* slab_provider;
  // Binding table for indirect references; may be empty.
  iree_hal_buffer_binding_table_t binding_table;
  // Device used to wrap host memory outside every Metal slab, such as shared
  // mapping-source slabs and host virtual reservations. Nil rejects such
  // references.
  id<MTLDevice> device;
  // Encoder that must make wrapped host memory resident.
  id<MTLComputeCommandEncoder> encoder;
  // Receives each wrapping MTLBuffer. The submitter keeps the array alive until
  // the command buffer completes, since replay command buffers do not retain
  // the resources they reference.
  NSMutableArray<id<MTLBuffer>>* transient_buffers;
} iree_hal_metal_resolver_t;

typedef uint32_t iree_hal_metal_recording_encode_flags_t;
enum iree_hal_metal_recording_encode_flag_bits_e {
  IREE_HAL_METAL_RECORDING_ENCODE_FLAG_NONE = 0u,
  // Wraps every command in a Metal debug group named after its kernel (or
  // "@fill", "@copy", "@update"), so GPU captures and the encoder execution
  // states of a failed command buffer name the command.
  IREE_HAL_METAL_RECORDING_ENCODE_FLAG_DEBUG_GROUPS = 1u << 0,
};

// Encodes |recording| into |encoder|. |staging| must hold
// recording->staging_length bytes starting at |staging_offset| and must be
// resident (the caller calls useResource: or keeps it in the residency set).
iree_status_t iree_hal_metal_recording_encode(
    const iree_hal_metal_recording_t* recording,
    const iree_hal_metal_resolver_t* resolver,
    const iree_hal_metal_builtins_t* builtins,
    id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> staging,
    uint64_t staging_offset, iree_hal_metal_recording_encode_flags_t flags);

// Returns the number of timestamped stages |recording| encodes under |mode|.
uint32_t iree_hal_metal_recording_count_stages(
    const iree_hal_metal_recording_t* recording,
    iree_hal_metal_profile_stage_mode_t mode);

// Resources for a profiled replay that times each stage.
typedef struct iree_hal_metal_recording_stage_params_t {
  // Command buffer receiving one compute encoder per stage.
  id<MTLCommandBuffer> command_buffer;
  iree_hal_metal_profile_stage_mode_t mode;
  // Timestamp sample buffers of IREE_HAL_METAL_PROFILE_SAMPLES_PER_BUFFER
  // samples, enough for every stage (see
  // iree_hal_metal_profile_sample_buffer_count).
  NSArray<id<MTLCounterSampleBuffer>>* sample_buffers;
  // Orders each stage after the previous one, replacing the barrier.
  // Orders consecutive stages: stage k waits for value k signaled after
  // stage k-1 ends.
  id<MTLEvent> event;
  // Label applied to every encoder, or nil.
  NSString* label;
} iree_hal_metal_recording_stage_params_t;

// Encodes |recording| into |params->command_buffer| with one compute encoder
// per stage, each bracketed by start/end timestamp samples, and fills
// |stages| with what each stage holds. |stage_capacity| must be at least
// iree_hal_metal_recording_count_stages(). |resolver->encoder| is replaced by
// each stage's encoder. Every encoder is ended on return.
iree_status_t iree_hal_metal_recording_encode_stages(
    const iree_hal_metal_recording_t* recording,
    const iree_hal_metal_resolver_t* resolver,
    const iree_hal_metal_builtins_t* builtins, id<MTLBuffer> staging,
    uint64_t staging_offset, iree_hal_metal_recording_encode_flags_t flags,
    const iree_hal_metal_recording_stage_params_t* params,
    iree_host_size_t stage_capacity, iree_hal_metal_profile_stage_t* stages,
    iree_host_size_t* out_stage_count);

// Writes executable metadata for every executable |recording| dispatches.
iree_status_t iree_hal_metal_recording_record_profile_executables(
    const iree_hal_metal_recording_t* recording,
    iree_hal_metal_profile_recorder_t* recorder);

// Builds one command-operation record per recorded command, plus a barrier
// record for each barrier folded into a command. The caller frees
// |out_operations| with |host_allocator|.
iree_status_t iree_hal_metal_recording_profile_operations(
    const iree_hal_metal_recording_t* recording, uint64_t command_buffer_id,
    iree_allocator_t host_allocator, iree_host_size_t* out_operation_count,
    iree_hal_profile_command_operation_record_t** out_operations);

// Adds the commands of |recording| to |submission|: dispatches by kernel with
// their grids, transfer and barrier counts, and the bytes bound to dispatches,
// resolving binding-table references through |binding_table|. Kernel names
// are borrowed from executables the recording retains.
// Writes the recording's full kernel histogram to |journal| the first time it
// is called for this recording (until the next reset); later calls do nothing.
iree_status_t iree_hal_metal_recording_journal_kernels(
    iree_hal_metal_recording_t* recording, iree_hal_metal_journal_t* journal,
    uint64_t sequence, iree_allocator_t host_allocator);

void iree_hal_metal_recording_summarize(
    const iree_hal_metal_recording_t* recording,
    iree_hal_buffer_binding_table_t binding_table,
    iree_hal_metal_journal_submission_t* submission);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_METAL_RECORDING_H_
