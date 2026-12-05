// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/profile.h"

#include <inttypes.h>
#include <string.h>

#include "iree/base/threading/mutex.h"
#include "iree/hal/utils/profile_event_ring.h"

// A Qwen-class decode token encodes ~640 stages, so the default holds roughly
// a hundred tokens between flushes.
#define IREE_HAL_METAL_PROFILE_DEFAULT_DISPATCH_EVENT_CAPACITY (64 * 1024)

iree_status_t iree_hal_metal_profile_stage_mode_parse(
    iree_string_view_t value, iree_hal_metal_profile_stage_mode_t* out_mode) {
  if (iree_string_view_is_empty(value) ||
      iree_string_view_equal(value, IREE_SV("barrier")) ||
      iree_string_view_equal(value, IREE_SV("wave"))) {
    *out_mode = IREE_HAL_METAL_PROFILE_STAGE_MODE_BARRIER;
    return iree_ok_status();
  }
  if (iree_string_view_equal(value, IREE_SV("command")) ||
      iree_string_view_equal(value, IREE_SV("dispatch"))) {
    *out_mode = IREE_HAL_METAL_PROFILE_STAGE_MODE_COMMAND;
    return iree_ok_status();
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unknown Metal profiling stage mode '%.*s'; expected "
                          "'barrier' or 'command'",
                          (int)value.size, value.data);
}

//===----------------------------------------------------------------------===//
// Emitted-id set
//===----------------------------------------------------------------------===//

typedef struct iree_hal_metal_profile_id_set_t {
  // Open-addressed nonzero ids; zero marks an empty slot.
  uint64_t* ids;
  // Power-of-two slot count.
  iree_host_size_t capacity;
  iree_host_size_t count;
} iree_hal_metal_profile_id_set_t;

static iree_host_size_t iree_hal_metal_profile_id_hash(uint64_t id) {
  id ^= id >> 33;
  id *= 0xff51afd7ed558ccdull;
  id ^= id >> 33;
  return (iree_host_size_t)id;
}

// Returns true if |id| is present; otherwise |out_slot| is its empty slot.
static bool iree_hal_metal_profile_id_set_find(
    const iree_hal_metal_profile_id_set_t* set, uint64_t id,
    iree_host_size_t* out_slot) {
  const iree_host_size_t mask = set->capacity - 1;
  iree_host_size_t slot = iree_hal_metal_profile_id_hash(id) & mask;
  while (set->ids[slot] != 0) {
    if (set->ids[slot] == id) {
      *out_slot = slot;
      return true;
    }
    slot = (slot + 1) & mask;
  }
  *out_slot = slot;
  return false;
}

static bool iree_hal_metal_profile_id_set_contains(
    const iree_hal_metal_profile_id_set_t* set, uint64_t id) {
  if (set->capacity == 0) return false;
  iree_host_size_t slot = 0;
  return iree_hal_metal_profile_id_set_find(set, id, &slot);
}

// Inserts |id|; |out_inserted| is false when it was already present.
static iree_status_t iree_hal_metal_profile_id_set_insert(
    iree_hal_metal_profile_id_set_t* set, uint64_t id,
    iree_allocator_t host_allocator, bool* out_inserted) {
  *out_inserted = false;
  if (iree_hal_metal_profile_id_set_contains(set, id)) {
    return iree_ok_status();
  }
  if ((set->count + 1) * 2 > set->capacity) {
    const iree_host_size_t new_capacity =
        set->capacity ? set->capacity * 2 : 64;
    uint64_t* new_ids = NULL;
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        host_allocator, new_capacity, sizeof(*new_ids), (void**)&new_ids));
    memset(new_ids, 0, new_capacity * sizeof(*new_ids));
    iree_hal_metal_profile_id_set_t new_set = {new_ids, new_capacity, 0};
    for (iree_host_size_t i = 0; i < set->capacity; ++i) {
      if (set->ids[i] == 0) continue;
      iree_host_size_t slot = 0;
      iree_hal_metal_profile_id_set_find(&new_set, set->ids[i], &slot);
      new_set.ids[slot] = set->ids[i];
      ++new_set.count;
    }
    iree_allocator_free(host_allocator, set->ids);
    *set = new_set;
  }
  iree_host_size_t slot = 0;
  iree_hal_metal_profile_id_set_find(set, id, &slot);
  set->ids[slot] = id;
  ++set->count;
  *out_inserted = true;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// iree_hal_metal_profile_recorder_t
//===----------------------------------------------------------------------===//

struct iree_hal_metal_profile_recorder_t {
  iree_allocator_t host_allocator;
  // Guards the dispatch ring and the emitted-id sets.
  iree_slim_mutex_t mutex;
  // Serializes every sink call: the file sink is not internally synchronized
  // and metadata is written from submitting threads while flushes run.
  iree_slim_mutex_t sink_mutex;
  // Owned copy of the session options; retains the sink.
  iree_hal_device_profiling_options_t options;
  iree_hal_device_profiling_options_storage_t* options_storage;
  iree_hal_profile_session_id_t session_id;
  // Queue identity stamped on dispatch event chunks.
  iree_hal_profile_queue_record_t queue_record;
  // True between sink begin_session and end_session.
  bool active;
  iree_hal_profile_event_ring_t dispatch_event_ring;
  iree_hal_profile_dispatch_event_t* dispatch_event_storage;
  struct {
    iree_hal_metal_profile_id_set_t executables;
    iree_hal_metal_profile_id_set_t command_buffers;
  } emitted;
};

static iree_hal_profile_chunk_metadata_t iree_hal_metal_profile_metadata(
    const iree_hal_metal_profile_recorder_t* recorder,
    iree_string_view_t content_type) {
  iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_profile_chunk_metadata_default();
  metadata.content_type = content_type;
  metadata.name = IREE_SV("metal");
  metadata.session_id = recorder->session_id;
  return metadata;
}

static iree_status_t iree_hal_metal_profile_write(
    iree_hal_metal_profile_recorder_t* recorder,
    const iree_hal_profile_chunk_metadata_t* metadata,
    iree_host_size_t iovec_count, const iree_const_byte_span_t* iovecs) {
  iree_slim_mutex_lock(&recorder->sink_mutex);
  iree_status_t status = iree_hal_profile_sink_write(
      recorder->options.sink, metadata, iovec_count, iovecs);
  iree_slim_mutex_unlock(&recorder->sink_mutex);
  return status;
}

static iree_status_t iree_hal_metal_profile_write_records(
    iree_hal_metal_profile_recorder_t* recorder,
    iree_string_view_t content_type, const void* records,
    iree_host_size_t record_count, iree_host_size_t record_size) {
  if (record_count == 0) return iree_ok_status();
  iree_host_size_t byte_length = 0;
  if (IREE_UNLIKELY(
          !iree_host_size_checked_mul(record_count, record_size, &byte_length))) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "Metal profile chunk size overflow");
  }
  const iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_metal_profile_metadata(recorder, content_type);
  const iree_const_byte_span_t iovec =
      iree_make_const_byte_span(records, byte_length);
  return iree_hal_metal_profile_write(recorder, &metadata, 1, &iovec);
}

static iree_host_size_t iree_hal_metal_profile_round_up_pow2(
    iree_host_size_t value) {
  iree_host_size_t result = 1;
  while (result < value) result <<= 1;
  return result;
}

iree_status_t iree_hal_metal_profile_recorder_allocate(
    const iree_hal_metal_profile_recorder_options_t* recorder_options,
    const iree_hal_device_profiling_options_t* profiling_options,
    iree_allocator_t host_allocator,
    iree_hal_metal_profile_recorder_t** out_recorder) {
  IREE_ASSERT_ARGUMENT(recorder_options);
  IREE_ASSERT_ARGUMENT(profiling_options);
  IREE_ASSERT_ARGUMENT(out_recorder);
  *out_recorder = NULL;
  if (profiling_options->data_families == IREE_HAL_DEVICE_PROFILING_DATA_NONE) {
    return iree_ok_status();
  }
  const iree_hal_device_profiling_data_families_t unsupported =
      profiling_options->data_families &
      ~iree_hal_metal_profile_supported_data_families();
  if (unsupported) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "Metal profiling does not produce data families "
                            "0x%" PRIx64 "; supported: dispatch-events, "
                            "executable-metadata",
                            (uint64_t)unsupported);
  }
  if (!profiling_options->sink) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal profiling requires a sink");
  }

  iree_hal_metal_profile_recorder_t* recorder = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*recorder),
                                             (void**)&recorder));
  memset(recorder, 0, sizeof(*recorder));
  recorder->host_allocator = host_allocator;
  recorder->session_id = recorder_options->session_id;
  recorder->queue_record = recorder_options->queue_record;
  iree_slim_mutex_initialize(&recorder->mutex);
  iree_slim_mutex_initialize(&recorder->sink_mutex);

  iree_status_t status = iree_hal_device_profiling_options_clone(
      profiling_options, host_allocator, &recorder->options,
      &recorder->options_storage);
  if (iree_status_is_ok(status) &&
      iree_hal_device_profiling_options_requests_data(
          &recorder->options, IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS)) {
    const iree_host_size_t capacity = iree_hal_metal_profile_round_up_pow2(
        recorder_options->dispatch_event_capacity
            ? recorder_options->dispatch_event_capacity
            : IREE_HAL_METAL_PROFILE_DEFAULT_DISPATCH_EVENT_CAPACITY);
    status = iree_allocator_malloc_array(
        host_allocator, capacity, sizeof(*recorder->dispatch_event_storage),
        (void**)&recorder->dispatch_event_storage);
    if (iree_status_is_ok(status)) {
      iree_hal_profile_event_ring_initialize(
          recorder->dispatch_event_storage,
          sizeof(*recorder->dispatch_event_storage), capacity,
          &recorder->dispatch_event_ring);
    }
  }
  bool session_begun = false;
  if (iree_status_is_ok(status)) {
    const iree_hal_profile_chunk_metadata_t metadata =
        iree_hal_metal_profile_metadata(recorder,
                                        IREE_HAL_PROFILE_CONTENT_TYPE_SESSION);
    status =
        iree_hal_profile_sink_begin_session(recorder->options.sink, &metadata);
    session_begun = iree_status_is_ok(status);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_metal_profile_write_records(
        recorder, IREE_HAL_PROFILE_CONTENT_TYPE_DEVICES,
        &recorder_options->device_record, 1,
        sizeof(recorder_options->device_record));
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_metal_profile_write_records(
        recorder, IREE_HAL_PROFILE_CONTENT_TYPE_QUEUES,
        &recorder_options->queue_record, 1,
        sizeof(recorder_options->queue_record));
  }
  if (iree_status_is_ok(status)) {
    recorder->active = true;
    *out_recorder = recorder;
    return iree_ok_status();
  }
  if (session_begun) {
    const iree_hal_profile_chunk_metadata_t metadata =
        iree_hal_metal_profile_metadata(recorder,
                                        IREE_HAL_PROFILE_CONTENT_TYPE_SESSION);
    status = iree_status_join(
        status, iree_hal_profile_sink_end_session(
                    recorder->options.sink, &metadata, iree_status_code(status)));
  }
  iree_hal_metal_profile_recorder_free(recorder);
  return status;
}

void iree_hal_metal_profile_recorder_free(
    iree_hal_metal_profile_recorder_t* recorder) {
  if (!recorder) return;
  iree_allocator_t host_allocator = recorder->host_allocator;
  iree_allocator_free(host_allocator, recorder->dispatch_event_storage);
  iree_allocator_free(host_allocator, recorder->emitted.executables.ids);
  iree_allocator_free(host_allocator, recorder->emitted.command_buffers.ids);
  iree_hal_device_profiling_options_storage_free(recorder->options_storage,
                                                 host_allocator);
  iree_slim_mutex_deinitialize(&recorder->sink_mutex);
  iree_slim_mutex_deinitialize(&recorder->mutex);
  iree_allocator_free(host_allocator, recorder);
}

bool iree_hal_metal_profile_recorder_captures_dispatches(
    const iree_hal_metal_profile_recorder_t* recorder) {
  return recorder && recorder->active &&
         iree_hal_device_profiling_options_requests_data(
             &recorder->options, IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS);
}

bool iree_hal_metal_profile_recorder_emits_metadata(
    const iree_hal_metal_profile_recorder_t* recorder) {
  return recorder && recorder->active &&
         iree_hal_device_profiling_options_requests_data(
             &recorder->options,
             IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS |
                 IREE_HAL_DEVICE_PROFILING_DATA_EXECUTABLE_METADATA);
}

// Marks |id| emitted in |set|; |out_should_emit| is true for the first caller.
static iree_status_t iree_hal_metal_profile_mark_emitted(
    iree_hal_metal_profile_recorder_t* recorder,
    iree_hal_metal_profile_id_set_t* set, uint64_t id, bool* out_should_emit) {
  iree_slim_mutex_lock(&recorder->mutex);
  iree_status_t status = iree_hal_metal_profile_id_set_insert(
      set, id, recorder->host_allocator, out_should_emit);
  iree_slim_mutex_unlock(&recorder->mutex);
  return status;
}

static bool iree_hal_metal_profile_has_emitted(
    iree_hal_metal_profile_recorder_t* recorder,
    const iree_hal_metal_profile_id_set_t* set, uint64_t id) {
  iree_slim_mutex_lock(&recorder->mutex);
  const bool found = iree_hal_metal_profile_id_set_contains(set, id);
  iree_slim_mutex_unlock(&recorder->mutex);
  return found;
}

iree_status_t iree_hal_metal_profile_recorder_record_executable(
    iree_hal_metal_profile_recorder_t* recorder,
    iree_hal_executable_t* executable, uint64_t executable_id) {
  if (!iree_hal_metal_profile_recorder_emits_metadata(recorder)) {
    return iree_ok_status();
  }
  if (IREE_UNLIKELY(executable_id == 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal profile executable ids must be nonzero");
  }
  if (iree_hal_metal_profile_has_emitted(
          recorder, &recorder->emitted.executables, executable_id)) {
    return iree_ok_status();
  }
  const iree_host_size_t function_count =
      iree_hal_executable_function_count(executable);
  if (IREE_UNLIKELY(function_count > UINT32_MAX)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "profile executable function count exceeds uint32");
  }

  // Function records carry their names inline; size them first.
  iree_host_size_t data_length = 0;
  for (iree_host_size_t i = 0; i < function_count; ++i) {
    iree_hal_executable_function_info_t info;
    memset(&info, 0, sizeof(info));
    IREE_RETURN_IF_ERROR(iree_hal_executable_function_info(
        executable, iree_hal_executable_function_from_index((uint32_t)i),
        &info));
    data_length +=
        sizeof(iree_hal_profile_executable_function_record_t) + info.name.size;
  }
  uint8_t* data = NULL;
  if (data_length) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(recorder->host_allocator,
                                               data_length, (void**)&data));
  }
  iree_status_t status = iree_ok_status();
  uint8_t* cursor = data;
  for (iree_host_size_t i = 0; i < function_count && iree_status_is_ok(status);
       ++i) {
    iree_hal_executable_function_info_t info;
    memset(&info, 0, sizeof(info));
    status = iree_hal_executable_function_info(
        executable, iree_hal_executable_function_from_index((uint32_t)i),
        &info);
    if (!iree_status_is_ok(status)) break;
    iree_hal_profile_executable_function_record_t record =
        iree_hal_profile_executable_function_record_default();
    record.record_length = (uint32_t)(sizeof(record) + info.name.size);
    record.executable_id = executable_id;
    record.function_ordinal = (uint32_t)i;
    record.constant_byte_length = info.constant_byte_length;
    record.binding_count = info.binding_count;
    record.parameter_count = info.parameter_count;
    memcpy(record.workgroup_size, info.workgroup_size,
           sizeof(record.workgroup_size));
    record.name_length = (uint32_t)info.name.size;
    memcpy(cursor, &record, sizeof(record));
    if (info.name.size) {
      memcpy(cursor + sizeof(record), info.name.data, info.name.size);
    }
    cursor += record.record_length;
  }

  bool should_emit = false;
  if (iree_status_is_ok(status)) {
    status = iree_hal_metal_profile_mark_emitted(
        recorder, &recorder->emitted.executables, executable_id, &should_emit);
  }
  if (iree_status_is_ok(status) && should_emit) {
    iree_hal_profile_executable_record_t executable_record =
        iree_hal_profile_executable_record_default();
    executable_record.executable_id = executable_id;
    executable_record.function_count = (uint32_t)function_count;
    status = iree_hal_metal_profile_write_records(
        recorder, IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLES, &executable_record,
        1, sizeof(executable_record));
  }
  if (iree_status_is_ok(status) && should_emit && data_length) {
    iree_hal_profile_chunk_metadata_t metadata =
        iree_hal_metal_profile_metadata(
            recorder, IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_FUNCTIONS);
    metadata.executable_id = executable_id;
    const iree_const_byte_span_t iovec =
        iree_make_const_byte_span(data, data_length);
    status = iree_hal_metal_profile_write(recorder, &metadata, 1, &iovec);
  }
  iree_allocator_free(recorder->host_allocator, data);
  return status;
}

bool iree_hal_metal_profile_recorder_has_command_buffer(
    iree_hal_metal_profile_recorder_t* recorder, uint64_t command_buffer_id) {
  return iree_hal_metal_profile_has_emitted(
      recorder, &recorder->emitted.command_buffers, command_buffer_id);
}

iree_status_t iree_hal_metal_profile_recorder_record_command_buffer(
    iree_hal_metal_profile_recorder_t* recorder,
    const iree_hal_profile_command_buffer_record_t* command_buffer,
    iree_host_size_t operation_count,
    const iree_hal_profile_command_operation_record_t* operations) {
  if (!iree_hal_metal_profile_recorder_emits_metadata(recorder)) {
    return iree_ok_status();
  }
  if (IREE_UNLIKELY(!command_buffer || command_buffer->command_buffer_id == 0 ||
                    (operation_count && !operations))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal profile command-buffer metadata requires a "
                            "nonzero id and its operations");
  }
  bool should_emit = false;
  IREE_RETURN_IF_ERROR(iree_hal_metal_profile_mark_emitted(
      recorder, &recorder->emitted.command_buffers,
      command_buffer->command_buffer_id, &should_emit));
  if (!should_emit) return iree_ok_status();
  IREE_RETURN_IF_ERROR(iree_hal_metal_profile_write_records(
      recorder, IREE_HAL_PROFILE_CONTENT_TYPE_COMMAND_BUFFERS, command_buffer,
      1, sizeof(*command_buffer)));
  return iree_hal_metal_profile_write_records(
      recorder, IREE_HAL_PROFILE_CONTENT_TYPE_COMMAND_OPERATIONS, operations,
      operation_count, sizeof(*operations));
}

// Returns true if |stage| matches the session capture filter.
static bool iree_hal_metal_profile_stage_matches(
    const iree_hal_metal_profile_recorder_t* recorder,
    const iree_hal_metal_profile_submission_t* submission,
    const iree_hal_metal_profile_stage_t* stage) {
  const iree_hal_profile_capture_filter_t* filter =
      &recorder->options.capture_filter;
  if (iree_hal_profile_capture_filter_is_default(filter)) return true;
  if (!iree_hal_profile_capture_filter_matches_location(
          filter, submission->command_buffer_id, stage->command_index,
          recorder->queue_record.physical_device_ordinal,
          recorder->queue_record.queue_ordinal)) {
    return false;
  }
  if (iree_any_bit_set(
          filter->flags,
          IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_EXECUTABLE_FUNCTION_PATTERN) &&
      !iree_string_view_match_pattern(stage->function_name,
                                      filter->executable_function_pattern)) {
    return false;
  }
  return true;
}

static bool iree_hal_metal_profile_tick_is_valid(uint64_t tick) {
  return tick != 0 && tick != UINT64_MAX;
}

static iree_status_t iree_hal_metal_profile_flush_dispatch_events(
    iree_hal_metal_profile_recorder_t* recorder);

iree_status_t iree_hal_metal_profile_recorder_append_stages(
    iree_hal_metal_profile_recorder_t* recorder,
    const iree_hal_metal_profile_submission_t* submission,
    iree_host_size_t stage_count, const iree_hal_metal_profile_stage_t* stages,
    const uint64_t* timestamps) {
  if (!iree_hal_metal_profile_recorder_captures_dispatches(recorder)) {
    return iree_ok_status();
  }
  iree_hal_profile_event_ring_t* ring = &recorder->dispatch_event_ring;
  uint64_t failed_sample_count = 0;
  for (iree_host_size_t i = 0; i < stage_count; ++i) {
    const iree_hal_metal_profile_stage_t* stage = &stages[i];
    if (stage->executable_id == 0 ||
        !iree_hal_metal_profile_stage_matches(recorder, submission, stage)) {
      continue;
    }
    const uint64_t start_tick = timestamps[i * 2 + 0];
    const uint64_t end_tick = timestamps[i * 2 + 1];
    if (!iree_hal_metal_profile_tick_is_valid(start_tick) ||
        !iree_hal_metal_profile_tick_is_valid(end_tick) ||
        end_tick < start_tick) {
      ++failed_sample_count;
      continue;
    }
    uint64_t position = 0;
    uint64_t event_id = 0;
    for (;;) {
      iree_slim_mutex_lock(&recorder->mutex);
      if (iree_hal_profile_event_ring_available_capacity(ring) != 0 &&
          iree_hal_profile_event_ring_try_append(ring, &position, &event_id)) {
        break;
      }
      iree_slim_mutex_unlock(&recorder->mutex);
      // Dispatch timelines are lossless: drain the ring from this thread.
      IREE_RETURN_IF_ERROR(
          iree_hal_metal_profile_flush_dispatch_events(recorder));
    }
    iree_hal_profile_dispatch_event_t* event =
        (iree_hal_profile_dispatch_event_t*)iree_hal_profile_event_ring_record_at(
            ring, position);
    *event = iree_hal_profile_dispatch_event_default();
    event->flags = stage->flags;
    if (submission->command_buffer_id) {
      event->flags |= IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
    }
    event->event_id = event_id;
    event->submission_id = submission->submission_id;
    event->command_buffer_id = submission->command_buffer_id;
    event->executable_id = stage->executable_id;
    event->command_index =
        submission->command_buffer_id ? stage->command_index : UINT32_MAX;
    event->function_ordinal = stage->function_ordinal;
    memcpy(event->workgroup_count, stage->workgroup_count,
           sizeof(event->workgroup_count));
    memcpy(event->workgroup_size, stage->workgroup_size,
           sizeof(event->workgroup_size));
    event->start_tick = start_tick;
    event->end_tick = end_tick;
    iree_slim_mutex_unlock(&recorder->mutex);
  }
  if (failed_sample_count) {
    iree_slim_mutex_lock(&recorder->mutex);
    ring->dropped_record_count += failed_sample_count;
    iree_slim_mutex_unlock(&recorder->mutex);
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_profile_flush_dispatch_events(
    iree_hal_metal_profile_recorder_t* recorder) {
  iree_hal_profile_event_ring_t* ring = &recorder->dispatch_event_ring;
  if (!ring->records) return iree_ok_status();
  iree_hal_profile_event_ring_snapshot_t snapshot;
  iree_slim_mutex_lock(&recorder->mutex);
  iree_status_t status = iree_hal_profile_event_ring_snapshot(ring, &snapshot);
  iree_slim_mutex_unlock(&recorder->mutex);
  IREE_RETURN_IF_ERROR(status);
  if (snapshot.record_count == 0 && snapshot.dropped_record_count == 0) {
    return iree_ok_status();
  }
  iree_hal_profile_chunk_metadata_t metadata = iree_hal_metal_profile_metadata(
      recorder, IREE_HAL_PROFILE_CONTENT_TYPE_DISPATCH_EVENTS);
  metadata.stream_id = recorder->queue_record.stream_id;
  metadata.physical_device_ordinal =
      recorder->queue_record.physical_device_ordinal;
  metadata.queue_ordinal = recorder->queue_record.queue_ordinal;
  if (snapshot.dropped_record_count) {
    metadata.flags |= IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED;
    metadata.dropped_record_count = snapshot.dropped_record_count;
  }
  // One chunk per contiguous span: consumers read a chunk's records from a
  // single iovec. The drop count rides on the first chunk only.
  if (snapshot.record_span_count == 0) {
    status = iree_hal_metal_profile_write(recorder, &metadata, 0, NULL);
  }
  for (iree_host_size_t i = 0;
       i < snapshot.record_span_count && iree_status_is_ok(status); ++i) {
    status = iree_hal_metal_profile_write(recorder, &metadata, 1,
                                          &snapshot.record_spans[i]);
    metadata.flags &= ~IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED;
    metadata.dropped_record_count = 0;
  }
  if (iree_status_is_ok(status)) {
    iree_slim_mutex_lock(&recorder->mutex);
    iree_hal_profile_event_ring_commit_snapshot(ring, &snapshot);
    iree_slim_mutex_unlock(&recorder->mutex);
  }
  return status;
}

iree_status_t iree_hal_metal_profile_recorder_write_clock_correlations(
    iree_hal_metal_profile_recorder_t* recorder, iree_host_size_t record_count,
    const iree_hal_profile_clock_correlation_record_t* records) {
  if (!recorder || !recorder->active || record_count == 0) {
    return iree_ok_status();
  }
  return iree_hal_metal_profile_write_records(
      recorder, IREE_HAL_PROFILE_CONTENT_TYPE_CLOCK_CORRELATIONS, records,
      record_count, sizeof(*records));
}

iree_status_t iree_hal_metal_profile_recorder_flush(
    iree_hal_metal_profile_recorder_t* recorder) {
  if (!recorder || !recorder->active) return iree_ok_status();
  return iree_hal_metal_profile_flush_dispatch_events(recorder);
}

iree_status_t iree_hal_metal_profile_recorder_end(
    iree_hal_metal_profile_recorder_t* recorder) {
  if (!recorder || !recorder->active) return iree_ok_status();
  iree_status_t status = iree_hal_metal_profile_flush_dispatch_events(recorder);
  const iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_metal_profile_metadata(recorder,
                                      IREE_HAL_PROFILE_CONTENT_TYPE_SESSION);
  iree_slim_mutex_lock(&recorder->sink_mutex);
  status = iree_status_join(
      status, iree_hal_profile_sink_end_session(recorder->options.sink,
                                                &metadata,
                                                iree_status_code(status)));
  iree_slim_mutex_unlock(&recorder->sink_mutex);
  recorder->active = false;
  return status;
}
