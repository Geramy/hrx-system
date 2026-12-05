// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/profile.h"

#include <cstring>
#include <vector>

#include "iree/base/api.h"
#include "iree/hal/cts/util/profile_test_util.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using iree::hal::cts::TestProfileSink;
using iree::hal::cts::TestProfileSinkAsBase;
using iree::hal::cts::TestProfileSinkInitialize;

static constexpr uint64_t kExecutableId = 7;
static constexpr uint64_t kCommandBufferId = 11;

//===----------------------------------------------------------------------===//
// Stage planning
//===----------------------------------------------------------------------===//

TEST(MetalProfileStageTest, ParsesStageModes) {
  iree_hal_metal_profile_stage_mode_t mode =
      IREE_HAL_METAL_PROFILE_STAGE_MODE_COMMAND;
  IREE_ASSERT_OK(
      iree_hal_metal_profile_stage_mode_parse(iree_string_view_empty(), &mode));
  EXPECT_EQ(IREE_HAL_METAL_PROFILE_STAGE_MODE_BARRIER, mode);
  IREE_ASSERT_OK(
      iree_hal_metal_profile_stage_mode_parse(IREE_SV("dispatch"), &mode));
  EXPECT_EQ(IREE_HAL_METAL_PROFILE_STAGE_MODE_COMMAND, mode);
  IREE_ASSERT_OK(iree_hal_metal_profile_stage_mode_parse(IREE_SV("wave"), &mode));
  EXPECT_EQ(IREE_HAL_METAL_PROFILE_STAGE_MODE_BARRIER, mode);
  iree_status_t status =
      iree_hal_metal_profile_stage_mode_parse(IREE_SV("kernel"), &mode);
  EXPECT_EQ(IREE_STATUS_INVALID_ARGUMENT, iree_status_code(status));
  iree_status_free(status);
}

// Barrier mode starts a stage at the first command and after each barrier, so
// barrier-free neighbors share a stage; command mode splits every command.
TEST(MetalProfileStageTest, StageBoundaries) {
  const bool barrier_before[] = {false, false, true, false, true};
  int barrier_stages = 0;
  int command_stages = 0;
  for (size_t i = 0; i < IREE_ARRAYSIZE(barrier_before); ++i) {
    barrier_stages += iree_hal_metal_profile_starts_stage(
        IREE_HAL_METAL_PROFILE_STAGE_MODE_BARRIER, i == 0, barrier_before[i]);
    command_stages += iree_hal_metal_profile_starts_stage(
        IREE_HAL_METAL_PROFILE_STAGE_MODE_COMMAND, i == 0, barrier_before[i]);
  }
  EXPECT_EQ(3, barrier_stages);
  EXPECT_EQ(5, command_stages);
}

TEST(MetalProfileStageTest, SampleLocationsSpillIntoFollowingBuffers) {
  const uint32_t samples = IREE_HAL_METAL_PROFILE_SAMPLES_PER_BUFFER;
  const uint32_t stages_per_buffer = samples / 2;

  iree_hal_metal_profile_sample_location_t first =
      iree_hal_metal_profile_stage_samples(0, samples);
  EXPECT_EQ(0u, first.buffer_index);
  EXPECT_EQ(0u, first.start_sample);
  EXPECT_EQ(1u, first.end_sample);

  iree_hal_metal_profile_sample_location_t last =
      iree_hal_metal_profile_stage_samples(stages_per_buffer - 1, samples);
  EXPECT_EQ(0u, last.buffer_index);
  EXPECT_EQ(samples - 2, last.start_sample);
  EXPECT_EQ(samples - 1, last.end_sample);

  iree_hal_metal_profile_sample_location_t spilled =
      iree_hal_metal_profile_stage_samples(stages_per_buffer + 3, samples);
  EXPECT_EQ(1u, spilled.buffer_index);
  EXPECT_EQ(6u, spilled.start_sample);
  EXPECT_EQ(7u, spilled.end_sample);

  EXPECT_EQ(0u, iree_hal_metal_profile_sample_buffer_count(0, samples));
  EXPECT_EQ(1u, iree_hal_metal_profile_sample_buffer_count(637, samples));
  EXPECT_EQ(1u, iree_hal_metal_profile_sample_buffer_count(stages_per_buffer,
                                                          samples));
  EXPECT_EQ(2u, iree_hal_metal_profile_sample_buffer_count(
                    stages_per_buffer + 1, samples));
}

//===----------------------------------------------------------------------===//
// Recorder
//===----------------------------------------------------------------------===//

static iree_hal_metal_profile_recorder_options_t RecorderOptions(
    iree_host_size_t dispatch_event_capacity = 0) {
  iree_hal_metal_profile_recorder_options_t options;
  memset(&options, 0, sizeof(options));
  options.session_id = 1;
  options.device_record = iree_hal_profile_device_record_default();
  options.device_record.physical_device_ordinal = 0;
  options.device_record.queue_count = 1;
  options.queue_record = iree_hal_profile_queue_record_default();
  options.queue_record.physical_device_ordinal = 0;
  options.queue_record.queue_ordinal = 0;
  options.queue_record.stream_id = 1;
  options.dispatch_event_capacity = dispatch_event_capacity;
  return options;
}

static iree_hal_metal_profile_stage_t DispatchStage(uint32_t command_index,
                                                    uint32_t command_count) {
  iree_hal_metal_profile_stage_t stage = iree_hal_metal_profile_stage_default();
  stage.command_index = command_index;
  stage.command_count = command_count;
  stage.dispatch_count = command_count;
  stage.executable_id = kExecutableId;
  stage.function_ordinal = 0;
  stage.workgroup_count[0] = 32;
  stage.workgroup_count[1] = 1;
  stage.workgroup_count[2] = 1;
  stage.workgroup_size[0] = 64;
  stage.workgroup_size[1] = 1;
  stage.workgroup_size[2] = 1;
  stage.function_name = IREE_SV("matmul_tile");
  return stage;
}

class MetalProfileRecorderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    TestProfileSinkInitialize(&sink_);
    sink_.expected_dispatch_flags =
        IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
    sink_.expected_workgroup_count[0] = 32;
  }

  iree_status_t Begin(iree_hal_device_profiling_options_t options,
                      iree_host_size_t dispatch_event_capacity = 0) {
    options.sink = TestProfileSinkAsBase(&sink_);
    const iree_hal_metal_profile_recorder_options_t recorder_options =
        RecorderOptions(dispatch_event_capacity);
    return iree_hal_metal_profile_recorder_allocate(
        &recorder_options, &options, iree_allocator_system(), &recorder_);
  }

  void End() {
    IREE_ASSERT_OK(iree_hal_metal_profile_recorder_end(recorder_));
    iree_hal_metal_profile_recorder_free(recorder_);
    recorder_ = nullptr;
  }

  void TearDown() override {
    if (recorder_) End();
  }

  static iree_hal_device_profiling_options_t DispatchOptions() {
    iree_hal_device_profiling_options_t options;
    memset(&options, 0, sizeof(options));
    options.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
    return options;
  }

  TestProfileSink sink_ = {};
  iree_hal_metal_profile_recorder_t* recorder_ = nullptr;
};

TEST_F(MetalProfileRecorderTest, NoDataFamiliesStartsNoSession) {
  iree_hal_device_profiling_options_t options;
  memset(&options, 0, sizeof(options));
  IREE_ASSERT_OK(Begin(options));
  EXPECT_EQ(nullptr, recorder_);
  EXPECT_EQ(0, sink_.begin_count);
}

TEST_F(MetalProfileRecorderTest, RejectsUnsupportedDataFamilies) {
  iree_hal_device_profiling_options_t options = DispatchOptions();
  options.data_families |= IREE_HAL_DEVICE_PROFILING_DATA_QUEUE_EVENTS;
  iree_status_t status = Begin(options);
  EXPECT_EQ(IREE_STATUS_UNIMPLEMENTED, iree_status_code(status));
  iree_status_free(status);
  EXPECT_EQ(nullptr, recorder_);
  EXPECT_EQ(0, sink_.begin_count);
}

TEST_F(MetalProfileRecorderTest, WritesSessionMetadataAndCommandBuffer) {
  IREE_ASSERT_OK(Begin(DispatchOptions()));
  EXPECT_TRUE(iree_hal_metal_profile_recorder_captures_dispatches(recorder_));
  EXPECT_TRUE(iree_hal_metal_profile_recorder_emits_metadata(recorder_));

  iree_hal_profile_command_buffer_record_t command_buffer =
      iree_hal_profile_command_buffer_record_default();
  command_buffer.command_buffer_id = kCommandBufferId;
  command_buffer.physical_device_ordinal = 0;
  iree_hal_profile_command_operation_record_t operation =
      iree_hal_profile_command_operation_record_default();
  operation.type = IREE_HAL_PROFILE_COMMAND_OPERATION_TYPE_DISPATCH;
  operation.command_index = 0;
  operation.command_buffer_id = kCommandBufferId;
  EXPECT_FALSE(iree_hal_metal_profile_recorder_has_command_buffer(
      recorder_, kCommandBufferId));
  IREE_ASSERT_OK(iree_hal_metal_profile_recorder_record_command_buffer(
      recorder_, &command_buffer, 1, &operation));
  EXPECT_TRUE(iree_hal_metal_profile_recorder_has_command_buffer(
      recorder_, kCommandBufferId));
  // A second execution of the same command buffer writes nothing new.
  IREE_ASSERT_OK(iree_hal_metal_profile_recorder_record_command_buffer(
      recorder_, &command_buffer, 1, &operation));
  End();

  EXPECT_EQ(1, sink_.begin_count);
  EXPECT_EQ(1, sink_.end_count);
  EXPECT_TRUE(sink_.saw_device_metadata);
  EXPECT_TRUE(sink_.saw_queue_metadata);
  EXPECT_EQ(1, sink_.command_buffer_metadata_count);
  EXPECT_EQ(1, sink_.command_operation_metadata_count);
  EXPECT_FALSE(sink_.write_after_end);
}

// One event per timed dispatch stage. Transfer-only stages carry no executable
// and are not appended; stages whose samples failed are dropped.
TEST_F(MetalProfileRecorderTest, AppendsOneEventPerTimedDispatchStage) {
  IREE_ASSERT_OK(Begin(DispatchOptions()));
  iree_hal_metal_profile_stage_t transfer_stage =
      iree_hal_metal_profile_stage_default();
  transfer_stage.command_index = 4;
  transfer_stage.command_count = 1;
  const iree_hal_metal_profile_stage_t stages[] = {
      DispatchStage(/*command_index=*/0, /*command_count=*/3),
      DispatchStage(/*command_index=*/2, /*command_count=*/1),
      transfer_stage,
      DispatchStage(/*command_index=*/6, /*command_count=*/1),
  };
  const uint64_t timestamps[] = {
      100, 250,                    // stage 0
      260, 400,                    // stage 1
      410, 420,                    // transfer stage, not appended
      0,   UINT64_MAX,             // failed samples, dropped
  };
  const iree_hal_metal_profile_submission_t submission = {
      /*submission_id=*/5,
      /*command_buffer_id=*/kCommandBufferId,
  };
  sink_.expected_dispatch_command_indices = {0, 2};
  IREE_ASSERT_OK(iree_hal_metal_profile_recorder_append_stages(
      recorder_, &submission, IREE_ARRAYSIZE(stages), stages, timestamps));
  IREE_ASSERT_OK(iree_hal_metal_profile_recorder_flush(recorder_));
  End();

  ASSERT_EQ(2u, sink_.dispatch_events.size());
  const iree_hal_profile_dispatch_event_t& first = sink_.dispatch_events[0];
  EXPECT_EQ(5u, first.submission_id);
  EXPECT_EQ(kCommandBufferId, first.command_buffer_id);
  EXPECT_EQ(kExecutableId, first.executable_id);
  EXPECT_EQ(100u, first.start_tick);
  EXPECT_EQ(250u, first.end_tick);
  EXPECT_EQ(64u, first.workgroup_size[0]);
  EXPECT_EQ(260u, sink_.dispatch_events[1].start_tick);
  EXPECT_EQ(400u, sink_.dispatch_events[1].end_tick);
  EXPECT_NE(first.event_id, sink_.dispatch_events[1].event_id);
}

TEST_F(MetalProfileRecorderTest, DirectQueueStagesHaveNoCommandIndex) {
  IREE_ASSERT_OK(Begin(DispatchOptions()));
  sink_.expected_dispatch_flags = IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_NONE;
  const iree_hal_metal_profile_stage_t stage = DispatchStage(0, 1);
  const uint64_t timestamps[] = {10, 20};
  const iree_hal_metal_profile_submission_t submission = {
      /*submission_id=*/1,
      /*command_buffer_id=*/0,
  };
  IREE_ASSERT_OK(iree_hal_metal_profile_recorder_append_stages(
      recorder_, &submission, 1, &stage, timestamps));
  End();
  ASSERT_EQ(1u, sink_.dispatch_events.size());
  EXPECT_EQ(UINT32_MAX, sink_.dispatch_events[0].command_index);
  EXPECT_EQ(0u, sink_.dispatch_events[0].command_buffer_id);
}

TEST_F(MetalProfileRecorderTest, CaptureFilterSelectsStageByCommandIndex) {
  iree_hal_device_profiling_options_t options = DispatchOptions();
  options.capture_filter.flags =
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_COMMAND_INDEX;
  options.capture_filter.command_index = 2;
  IREE_ASSERT_OK(Begin(options));
  const iree_hal_metal_profile_stage_t stages[] = {DispatchStage(0, 1),
                                                   DispatchStage(2, 1)};
  const uint64_t timestamps[] = {10, 20, 30, 40};
  const iree_hal_metal_profile_submission_t submission = {1, kCommandBufferId};
  sink_.expected_dispatch_command_indices = {2};
  IREE_ASSERT_OK(iree_hal_metal_profile_recorder_append_stages(
      recorder_, &submission, IREE_ARRAYSIZE(stages), stages, timestamps));
  End();
  ASSERT_EQ(1u, sink_.dispatch_events.size());
  EXPECT_EQ(2u, sink_.dispatch_events[0].command_index);
}

TEST_F(MetalProfileRecorderTest, CaptureFilterMatchesFunctionName) {
  iree_hal_device_profiling_options_t options = DispatchOptions();
  options.capture_filter.flags =
      IREE_HAL_PROFILE_CAPTURE_FILTER_FLAG_EXECUTABLE_FUNCTION_PATTERN;
  options.capture_filter.executable_function_pattern = IREE_SV("rms_*");
  IREE_ASSERT_OK(Begin(options));
  iree_hal_metal_profile_stage_t stages[] = {DispatchStage(0, 1),
                                             DispatchStage(2, 1)};
  stages[1].function_name = IREE_SV("rms_norm");
  const uint64_t timestamps[] = {10, 20, 30, 40};
  const iree_hal_metal_profile_submission_t submission = {1, kCommandBufferId};
  sink_.expected_dispatch_command_indices = {2};
  IREE_ASSERT_OK(iree_hal_metal_profile_recorder_append_stages(
      recorder_, &submission, IREE_ARRAYSIZE(stages), stages, timestamps));
  End();
  ASSERT_EQ(1u, sink_.dispatch_events.size());
}

// A full ring drains to the sink from the appending thread; no event is lost.
TEST_F(MetalProfileRecorderTest, FullRingFlushesWithoutLoss) {
  IREE_ASSERT_OK(Begin(DispatchOptions(), /*dispatch_event_capacity=*/2));
  std::vector<iree_hal_metal_profile_stage_t> stages;
  std::vector<uint64_t> timestamps;
  for (uint32_t i = 0; i < 7; ++i) {
    stages.push_back(DispatchStage(i * 2, 1));
    timestamps.push_back(100 * (i + 1));
    timestamps.push_back(100 * (i + 1) + 50);
    sink_.expected_dispatch_command_indices.push_back(i * 2);
  }
  const iree_hal_metal_profile_submission_t submission = {3, kCommandBufferId};
  IREE_ASSERT_OK(iree_hal_metal_profile_recorder_append_stages(
      recorder_, &submission, stages.size(), stages.data(), timestamps.data()));
  End();
  ASSERT_EQ(7u, sink_.dispatch_events.size());
  for (uint32_t i = 0; i < 7; ++i) {
    EXPECT_EQ(100u * (i + 1), sink_.dispatch_events[i].start_tick);
  }
}

// Records dispatch-event chunk metadata so truncation reporting is visible.
struct ChunkRecordingSink {
  iree_hal_resource_t resource;
  uint64_t dropped_record_count = 0;
  int truncated_chunk_count = 0;
  iree_host_size_t dispatch_event_count = 0;
};

static void ChunkRecordingSinkDestroy(iree_hal_profile_sink_t* sink) {}

static iree_status_t ChunkRecordingSinkBeginSession(
    iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* metadata) {
  return iree_ok_status();
}

static iree_status_t ChunkRecordingSinkWrite(
    iree_hal_profile_sink_t* base_sink,
    const iree_hal_profile_chunk_metadata_t* metadata,
    iree_host_size_t iovec_count, const iree_const_byte_span_t* iovecs) {
  auto* sink = reinterpret_cast<ChunkRecordingSink*>(base_sink);
  if (!iree_string_view_equal(metadata->content_type,
                              IREE_HAL_PROFILE_CONTENT_TYPE_DISPATCH_EVENTS)) {
    return iree_ok_status();
  }
  if (metadata->flags & IREE_HAL_PROFILE_CHUNK_FLAG_TRUNCATED) {
    ++sink->truncated_chunk_count;
    sink->dropped_record_count += metadata->dropped_record_count;
  }
  for (iree_host_size_t i = 0; i < iovec_count; ++i) {
    sink->dispatch_event_count +=
        iovecs[i].data_length / sizeof(iree_hal_profile_dispatch_event_t);
  }
  return iree_ok_status();
}

static iree_status_t ChunkRecordingSinkEndSession(
    iree_hal_profile_sink_t* sink,
    const iree_hal_profile_chunk_metadata_t* metadata,
    iree_status_code_t session_status_code) {
  return iree_ok_status();
}

static const iree_hal_profile_sink_vtable_t kChunkRecordingSinkVtable = {
    /*destroy=*/ChunkRecordingSinkDestroy,
    /*begin_session=*/ChunkRecordingSinkBeginSession,
    /*write=*/ChunkRecordingSinkWrite,
    /*end_session=*/ChunkRecordingSinkEndSession,
};

TEST(MetalProfileRecorderTruncationTest, FailedSamplesAreReportedAsDropped) {
  ChunkRecordingSink sink;
  iree_hal_resource_initialize(&kChunkRecordingSinkVtable, &sink.resource);
  iree_hal_device_profiling_options_t options;
  memset(&options, 0, sizeof(options));
  options.data_families = IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS;
  options.sink = reinterpret_cast<iree_hal_profile_sink_t*>(&sink);
  const iree_hal_metal_profile_recorder_options_t recorder_options =
      RecorderOptions();
  iree_hal_metal_profile_recorder_t* recorder = nullptr;
  IREE_ASSERT_OK(iree_hal_metal_profile_recorder_allocate(
      &recorder_options, &options, iree_allocator_system(), &recorder));
  const iree_hal_metal_profile_stage_t stages[] = {
      DispatchStage(0, 1), DispatchStage(2, 1), DispatchStage(4, 1)};
  // Stage 1 ends before it starts; stage 2 reports a failed sample.
  const uint64_t timestamps[] = {10, 20, 40, 30, 50, UINT64_MAX};
  const iree_hal_metal_profile_submission_t submission = {1, kCommandBufferId};
  IREE_ASSERT_OK(iree_hal_metal_profile_recorder_append_stages(
      recorder, &submission, IREE_ARRAYSIZE(stages), stages, timestamps));
  IREE_ASSERT_OK(iree_hal_metal_profile_recorder_end(recorder));
  iree_hal_metal_profile_recorder_free(recorder);
  EXPECT_EQ(1u, sink.dispatch_event_count);
  EXPECT_EQ(1, sink.truncated_chunk_count);
  EXPECT_EQ(2u, sink.dropped_record_count);
}

}  // namespace
