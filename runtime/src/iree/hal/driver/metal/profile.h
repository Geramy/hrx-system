// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_METAL_PROFILE_H_
#define IREE_HAL_DRIVER_METAL_PROFILE_H_

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

//===----------------------------------------------------------------------===//
// Stage planning
//===----------------------------------------------------------------------===//

// Apple GPUs sample counters only at stage (encoder) boundaries, so a profiled
// submission encodes one compute encoder per stage and brackets each with a
// start/end timestamp sample. A stage is the unit a dispatch event times.
typedef enum iree_hal_metal_profile_stage_mode_e {
  // One stage per barrier-separated wave: a new encoder starts at the first
  // command and at every command recorded after a barrier. Concurrency within
  // a wave is preserved.
  IREE_HAL_METAL_PROFILE_STAGE_MODE_BARRIER = 0,
  // One stage per command. Commands that a wave would run concurrently are
  // serialized, so each stage times a single kernel in isolation.
  IREE_HAL_METAL_PROFILE_STAGE_MODE_COMMAND = 1,
} iree_hal_metal_profile_stage_mode_t;

// Parses the stage mode named by |value| ("barrier"/"wave" or
// "command"/"dispatch"). An empty value selects BARRIER.
iree_status_t iree_hal_metal_profile_stage_mode_parse(
    iree_string_view_t value, iree_hal_metal_profile_stage_mode_t* out_mode);

// Returns true if a command begins a new stage under |mode|.
static inline bool iree_hal_metal_profile_starts_stage(
    iree_hal_metal_profile_stage_mode_t mode, bool is_first_command,
    bool barrier_before) {
  return is_first_command || barrier_before ||
         mode == IREE_HAL_METAL_PROFILE_STAGE_MODE_COMMAND;
}

// Timestamp samples one MTLCounterSampleBuffer holds. Each stage takes two
// (start and end of its encoder), so a buffer covers half as many stages.
#define IREE_HAL_METAL_PROFILE_SAMPLES_PER_BUFFER 4096u

// Location of the two timestamp samples of one stage.
typedef struct iree_hal_metal_profile_sample_location_t {
  // Index of the sample buffer within the submission's buffer list.
  uint32_t buffer_index;
  // Sample index written at the start of the stage's encoder.
  uint32_t start_sample;
  // Sample index written at the end of the stage's encoder.
  uint32_t end_sample;
} iree_hal_metal_profile_sample_location_t;

// Returns where |stage_index| writes its samples when each sample buffer holds
// |samples_per_buffer| samples (an even count of at least two).
static inline iree_hal_metal_profile_sample_location_t
iree_hal_metal_profile_stage_samples(uint32_t stage_index,
                                     uint32_t samples_per_buffer) {
  const uint32_t stages_per_buffer = samples_per_buffer / 2;
  const uint32_t slot = stage_index % stages_per_buffer;
  iree_hal_metal_profile_sample_location_t location;
  location.buffer_index = stage_index / stages_per_buffer;
  location.start_sample = slot * 2;
  location.end_sample = slot * 2 + 1;
  return location;
}

// Returns the number of sample buffers |stage_count| stages need.
static inline uint32_t iree_hal_metal_profile_sample_buffer_count(
    uint32_t stage_count, uint32_t samples_per_buffer) {
  const uint32_t stages_per_buffer = samples_per_buffer / 2;
  return (stage_count + stages_per_buffer - 1) / stages_per_buffer;
}

// One encoded stage, captured at encode time and timed at completion.
// The dispatch identity is that of the first dispatch in the stage, which
// names the stage in tools that aggregate by executable function; command
// operation records name every command of the stage.
typedef struct iree_hal_metal_profile_stage_t {
  // HAL command index of the first command in the stage, or UINT32_MAX for a
  // direct queue operation.
  uint32_t command_index;
  // Number of recorded commands (dispatches and transfers) in the stage.
  uint32_t command_count;
  // Number of dispatches in the stage.
  uint32_t dispatch_count;
  // Dispatch event flags of the first dispatch (indirect parameters).
  iree_hal_profile_dispatch_event_flags_t flags;
  // Profile executable id of the first dispatch, or 0 for a stage holding
  // only fills, copies, and updates.
  uint64_t executable_id;
  // Function ordinal of the first dispatch, or UINT32_MAX.
  uint32_t function_ordinal;
  // Workgroup counts and sizes of the first dispatch.
  uint32_t workgroup_count[3];
  uint32_t workgroup_size[3];
  // Name of the first dispatch's function, borrowed from its executable, which
  // the submission keeps alive until the stage is appended.
  iree_string_view_t function_name;
} iree_hal_metal_profile_stage_t;

// Returns a stage with no commands.
static inline iree_hal_metal_profile_stage_t
iree_hal_metal_profile_stage_default(void) {
  iree_hal_metal_profile_stage_t stage;
  memset(&stage, 0, sizeof(stage));
  stage.command_index = UINT32_MAX;
  stage.function_ordinal = UINT32_MAX;
  return stage;
}

//===----------------------------------------------------------------------===//
// iree_hal_metal_profile_recorder_t
//===----------------------------------------------------------------------===//

typedef struct iree_hal_metal_profile_recorder_t
    iree_hal_metal_profile_recorder_t;

// Returns the data families Metal profiling produces. Dispatch events imply
// the executable and command-buffer metadata that name them.
static inline iree_hal_device_profiling_data_families_t
iree_hal_metal_profile_supported_data_families(void) {
  return IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
         IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA;
}

// Session description supplied at begin.
typedef struct iree_hal_metal_profile_recorder_options_t {
  // Process-local profiling session identifier assigned by the HAL.
  iree_hal_profile_session_id_t session_id;
  // Physical device record written at session begin.
  iree_hal_profile_device_record_t device_record;
  // Queue record written at session begin; its stream id and ordinals scope
  // every dispatch event chunk.
  iree_hal_profile_queue_record_t queue_record;
  // Dispatch events retained between flushes; 0 selects the default. Rounded
  // up to a power of two. A full ring is flushed from the appending thread.
  iree_host_size_t dispatch_event_capacity;
} iree_hal_metal_profile_recorder_options_t;

// Begins a session on |profiling_options->sink| and writes the device and
// queue records. Returns OK with |out_recorder| NULL when no data family is
// requested; fails with UNIMPLEMENTED when an unsupported family is requested.
iree_status_t iree_hal_metal_profile_recorder_allocate(
    const iree_hal_metal_profile_recorder_options_t* recorder_options,
    const iree_hal_device_profiling_options_t* profiling_options,
    iree_allocator_t host_allocator,
    iree_hal_metal_profile_recorder_t** out_recorder);

// Frees |recorder|. Callers end the session first to observe sink failures.
void iree_hal_metal_profile_recorder_free(
    iree_hal_metal_profile_recorder_t* recorder);

// Returns true when submissions must be encoded with timestamped stages.
bool iree_hal_metal_profile_recorder_captures_dispatches(
    const iree_hal_metal_profile_recorder_t* recorder);

// Returns true when executable and command-buffer metadata is emitted.
bool iree_hal_metal_profile_recorder_emits_metadata(
    const iree_hal_metal_profile_recorder_t* recorder);

// Writes executable and function records for |executable| once per session.
iree_status_t iree_hal_metal_profile_recorder_record_executable(
    iree_hal_metal_profile_recorder_t* recorder,
    iree_hal_executable_t* executable, uint64_t executable_id);

// Returns true when |command_buffer_id| metadata was already written.
bool iree_hal_metal_profile_recorder_has_command_buffer(
    iree_hal_metal_profile_recorder_t* recorder, uint64_t command_buffer_id);

// Writes the command-buffer record and its operation records once per
// session.
iree_status_t iree_hal_metal_profile_recorder_record_command_buffer(
    iree_hal_metal_profile_recorder_t* recorder,
    const iree_hal_profile_command_buffer_record_t* command_buffer,
    iree_host_size_t operation_count,
    const iree_hal_profile_command_operation_record_t* operations);

// Submission identity shared by the stages of one MTLCommandBuffer.
typedef struct iree_hal_metal_profile_submission_t {
  // Queue submission epoch.
  uint64_t submission_id;
  // HAL command-buffer profile id, or 0 for a direct queue operation.
  uint64_t command_buffer_id;
} iree_hal_metal_profile_submission_t;

// Appends one dispatch event per timed stage. |timestamps| holds a start and
// an end tick per stage. Stages without a dispatch are not appended (tools
// require executable metadata for every event); stages that fail the capture
// filter are skipped; stages whose samples Metal reported as failed (zero,
// all-ones, or end before start) are dropped and reported as truncation.
iree_status_t iree_hal_metal_profile_recorder_append_stages(
    iree_hal_metal_profile_recorder_t* recorder,
    const iree_hal_metal_profile_submission_t* submission,
    iree_host_size_t stage_count, const iree_hal_metal_profile_stage_t* stages,
    const uint64_t* timestamps);

// Writes clock-correlation records directly to the sink.
iree_status_t iree_hal_metal_profile_recorder_write_clock_correlations(
    iree_hal_metal_profile_recorder_t* recorder, iree_host_size_t record_count,
    const iree_hal_profile_clock_correlation_record_t* records);

// Writes retained dispatch events to the sink.
iree_status_t iree_hal_metal_profile_recorder_flush(
    iree_hal_metal_profile_recorder_t* recorder);

// Flushes and ends the sink session. A second call is a no-op.
iree_status_t iree_hal_metal_profile_recorder_end(
    iree_hal_metal_profile_recorder_t* recorder);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_METAL_PROFILE_H_
