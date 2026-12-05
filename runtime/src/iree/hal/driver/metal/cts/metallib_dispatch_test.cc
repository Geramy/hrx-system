// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Metal metallib executable coverage: loads the copy_i32 kernel compiled by the
// native Loom Metal target (metal:air2.8+bda) and runs it through queue
// dispatch, recorded command buffers (direct and binding table references),
// GPU-ordered queue chains, and host-deferred waits.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "iree/hal/cts/util/profile_test_util.h"
#include "iree/hal/cts/util/test_base.h"
#include "iree/hal/driver/metal/cts/metallib_testdata.h"

namespace iree::hal::cts {

using ::testing::ContainerEq;

static iree_const_byte_span_t MetalTestExecutable(const char* file_name) {
  const iree_file_toc_t* toc = iree_hal_metal_cts_metallib_testdata_create();
  for (iree_host_size_t i = 0; i < iree_hal_metal_cts_metallib_testdata_size();
       ++i) {
    if (std::strcmp(toc[i].name, file_name) == 0) {
      return iree_make_const_byte_span(toc[i].data, toc[i].size);
    }
  }
  ADD_FAILURE() << "Metal test executable not found: " << file_name;
  return iree_const_byte_span_empty();
}

static const iree_hal_barrier_t kExecutionBarrier = {
    .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH |
                         IREE_HAL_EXECUTION_STAGE_TRANSFER |
                         IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE,
    .target_stage_mask = IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE |
                         IREE_HAL_EXECUTION_STAGE_DISPATCH |
                         IREE_HAL_EXECUTION_STAGE_TRANSFER,
    .flags = IREE_HAL_BARRIER_FLAG_NONE,
    .effects = {},
    .memory_barrier_count = 0,
    .memory_barriers = nullptr,
    .buffer_barrier_count = 0,
    .buffer_barriers = nullptr,
};

class MetalMetallibDispatchTest : public CtsTestBase<> {
 protected:
  static constexpr iree_host_size_t kElementCount = 4;
  static constexpr iree_device_size_t kByteLength =
      kElementCount * sizeof(int32_t);

  void SetUp() override {
    CtsTestBase::SetUp();
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    queue_ = QueueForCommandCategories(IREE_HAL_COMMAND_CATEGORY_DISPATCH);
    ASSERT_NE(nullptr, queue_);
    const iree_hal_executable_target_selection_result_t target_result =
        SelectExecutableTarget(IREE_SV("metal"), IREE_SV("air2.8+bda"));
    ASSERT_EQ(IREE_HAL_EXECUTABLE_TARGET_SELECTION_OUTCOME_SELECTED,
              target_result.outcome);
    IREE_ASSERT_OK(
        LoadExecutable(iree_hal_queue_family(queue_), target_result.target,
                       IREE_HAL_EXECUTABLE_LOAD_FLAG_NONE,
                       MetalTestExecutable("copy_i32.metallib"), &executable_));
    const int32_t input_data[kElementCount] = {1, -2, 30, 400};
    IREE_ASSERT_OK(CreateDeviceBufferWithData(input_data, sizeof(input_data),
                                              input_buffer_.out()));
    IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, output_buffer_.out()));
  }

  void TearDown() override {
    input_buffer_.reset();
    output_buffer_.reset();
    iree_hal_executable_release(executable_);
    executable_ = nullptr;
    CtsTestBase::TearDown();
  }

  iree_hal_buffer_ref_list_t DirectBindings(iree_hal_buffer_t* input,
                                            iree_hal_buffer_t* output) {
    refs_[0] = iree_hal_make_buffer_ref(input, 0, kByteLength);
    refs_[1] = iree_hal_make_buffer_ref(output, 0, kByteLength);
    return {2, refs_};
  }

  void ExpectOutput(iree_hal_buffer_t* buffer,
                    std::vector<int32_t> expected = {1, -2, 30, 400}) {
    EXPECT_THAT(ReadBufferData<int32_t>(buffer), ContainerEq(expected));
  }

  iree_hal_queue_t* queue_ = nullptr;
  iree_hal_executable_t* executable_ = nullptr;
  Ref<iree_hal_buffer_t> input_buffer_;
  Ref<iree_hal_buffer_t> output_buffer_;
  iree_hal_buffer_ref_t refs_[2];
};

TEST_P(MetalMetallibDispatchTest, ReflectsExportMetadata) {
  iree_hal_executable_function_info_t info;
  IREE_ASSERT_OK(iree_hal_executable_function_info(
      executable_, iree_hal_executable_function_from_index(0), &info));
  EXPECT_EQ(std::string("copy_i32"),
            std::string(info.name.data, info.name.size));
  EXPECT_EQ(2u, info.binding_count);
  EXPECT_EQ(0u, info.constant_byte_length);
  EXPECT_EQ(4u, info.workgroup_size[0]);
  EXPECT_EQ(1u, info.workgroup_size[1]);
  EXPECT_EQ(1u, info.workgroup_size[2]);
  EXPECT_EQ(1u, iree_hal_executable_function_count(executable_));
}

// Apple GPUs report their core count in the IORegistry; the dispatch family
// exposes those cores as one indivisible execution resource so compilers can
// size persistent grids from the queue's capacity.
TEST_P(MetalMetallibDispatchTest, ReportsGpuCoresAsExecutionUnits) {
  const iree_hal_queue_family_spec_t* family =
      iree_hal_queue_family_spec(iree_hal_queue_family(queue_));
  ASSERT_GT(family->execution_unit_count, 0u);
  ASSERT_EQ(1u, family->execution_resource_count);
  EXPECT_EQ(family->execution_unit_count,
            family->execution_resources[0].execution_unit_count);
}

// Host memory outside every Metal slab (process heap here; shared mapping
// sources and host virtual reservations in practice) is still reachable by
// queue transfers and dispatch bindings through direct references.
TEST_P(MetalMetallibDispatchTest, HostHeapDirectReferences) {
  // Offset into the allocation so the referenced range is not page aligned.
  std::vector<int32_t> storage(kElementCount + 3, 0);
  Ref<iree_hal_buffer_t> host_buffer;
  IREE_ASSERT_OK(iree_hal_heap_buffer_wrap(
      {.queue_family_affinity = IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY},
      IREE_HAL_MEMORY_TYPE_HOST_LOCAL | IREE_HAL_MEMORY_TYPE_HOST_COHERENT |
          IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE,
      IREE_HAL_MEMORY_ACCESS_ALL,
      IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_DISPATCH,
      kByteLength,
      iree_make_byte_span(storage.data() + 3, kByteLength),
      iree_hal_buffer_release_callback_null(), iree_allocator_system(),
      host_buffer.out()));

  const uint32_t pattern = 7;
  SemaphoreList filled(device_, {0}, {1});
  IREE_ASSERT_OK(iree_hal_queue_fill_linear(
      queue_, iree_hal_semaphore_list_empty(), filled, host_buffer, 0,
      kByteLength, &pattern, sizeof(pattern), /*barriers=*/nullptr,
      IREE_HAL_FILL_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(filled, iree_infinite_timeout(),
                                              IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_THAT(std::vector<int32_t>(storage.begin() + 3, storage.end()),
              ContainerEq(std::vector<int32_t>{7, 7, 7, 7}));
  EXPECT_EQ(0, storage[2]);

  const int32_t update_data[2] = {11, 12};
  SemaphoreList updated(device_, {0}, {1});
  IREE_ASSERT_OK(iree_hal_queue_update_linear(
      queue_, iree_hal_semaphore_list_empty(), updated, update_data, 0,
      host_buffer, sizeof(int32_t), sizeof(update_data), /*barriers=*/nullptr,
      IREE_HAL_UPDATE_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(updated, iree_infinite_timeout(),
                                              IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_THAT(std::vector<int32_t>(storage.begin() + 3, storage.end()),
              ContainerEq(std::vector<int32_t>{7, 11, 12, 7}));

  // Host to device and back through the dispatch, then device to host.
  SemaphoreList copied(device_, {0}, {1});
  IREE_ASSERT_OK(iree_hal_queue_copy_linear(
      queue_, iree_hal_semaphore_list_empty(), copied, input_buffer_, 0,
      host_buffer, 0, kByteLength, /*barriers=*/nullptr,
      IREE_HAL_COPY_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(copied, iree_infinite_timeout(),
                                              IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_THAT(std::vector<int32_t>(storage.begin() + 3, storage.end()),
              ContainerEq(std::vector<int32_t>{1, -2, 30, 400}));

  SemaphoreList dispatched(device_, {0}, {1});
  IREE_ASSERT_OK(iree_hal_queue_dispatch(
      queue_, iree_hal_semaphore_list_empty(), dispatched, executable_,
      iree_hal_executable_function_from_index(0),
      iree_hal_make_static_dispatch_config(1, 1, 1),
      iree_const_byte_span_empty(), DirectBindings(host_buffer, output_buffer_),
      /*barriers=*/nullptr, IREE_HAL_DISPATCH_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      dispatched, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  ExpectOutput(output_buffer_);
}

// Apple GPU family 9 and later devices also advertise an exact target naming
// their newest family; the same metallib loads and runs through it.
TEST_P(MetalMetallibDispatchTest, ExactFamilyTargetDispatch) {
  const iree_hal_executable_target_t* exact_target = nullptr;
  for (iree_string_view_t target_key :
       {IREE_SV("air2.8+bda+apple10"), IREE_SV("air2.8+bda+apple9")}) {
    iree_hal_executable_target_selection_t selection = {};
    selection.family = IREE_SV("metal");
    selection.target_key = target_key;
    selection.kind_flags = IREE_HAL_EXECUTABLE_TARGET_KIND_FLAG_EXACT;
    const iree_hal_executable_target_selection_result_t result =
        iree_hal_device_spec_select_executable_target(
            iree_hal_device_spec(device_), &selection);
    if (result.outcome ==
        IREE_HAL_EXECUTABLE_TARGET_SELECTION_OUTCOME_SELECTED) {
      exact_target = result.target;
      break;
    }
  }
  if (exact_target == nullptr) {
    GTEST_SKIP() << "device runs no modeled Apple GPU family";
  }
  EXPECT_EQ(IREE_HAL_EXECUTABLE_TARGET_KIND_EXACT, exact_target->kind);
  iree_hal_executable_t* exact_executable = nullptr;
  IREE_ASSERT_OK(LoadExecutable(iree_hal_queue_family(queue_), exact_target,
                                IREE_HAL_EXECUTABLE_LOAD_FLAG_NONE,
                                MetalTestExecutable("copy_i32.metallib"),
                                &exact_executable));
  SemaphoreList signal(device_, {0}, {1});
  iree_status_t status = iree_hal_queue_dispatch(
      queue_, iree_hal_semaphore_list_empty(), signal, exact_executable,
      iree_hal_executable_function_from_index(0),
      iree_hal_make_static_dispatch_config(1, 1, 1),
      iree_const_byte_span_empty(),
      DirectBindings(input_buffer_, output_buffer_), /*barriers=*/nullptr,
      IREE_HAL_DISPATCH_FLAG_NONE);
  if (iree_status_is_ok(status)) {
    status = iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                          IREE_ASYNC_WAIT_FLAG_NONE);
  }
  iree_hal_executable_release(exact_executable);
  IREE_ASSERT_OK(status);
  ExpectOutput(output_buffer_);
}

TEST_P(MetalMetallibDispatchTest, QueueDispatch) {
  SemaphoreList signal(device_, {0}, {1});
  IREE_ASSERT_OK(iree_hal_queue_dispatch(
      queue_, iree_hal_semaphore_list_empty(), signal, executable_,
      iree_hal_executable_function_from_index(0),
      iree_hal_make_static_dispatch_config(1, 1, 1),
      iree_const_byte_span_empty(),
      DirectBindings(input_buffer_, output_buffer_), /*barriers=*/nullptr,
      IREE_HAL_DISPATCH_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                              IREE_ASYNC_WAIT_FLAG_NONE));
  CheckSemaphoreValue(signal.semaphores[0], 1);
  ExpectOutput(output_buffer_);
}

// copy_i32 states 4-byte alignment for both bindings, which the compiler
// publishes as binding records. A binding address that breaks the stated
// alignment is rejected before the kernel runs, leaving the output untouched.
TEST_P(MetalMetallibDispatchTest, RejectsBindingBelowStatedAlignment) {
  Ref<iree_hal_buffer_t> input;
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength + 2, input.out()));
  Ref<iree_hal_command_buffer_t> command_buffer;
  IREE_ASSERT_OK(CreateCommandBuffer(
      IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, IREE_HAL_COMMAND_CATEGORY_DISPATCH,
      /*binding_capacity=*/0, command_buffer.out()));
  const iree_hal_buffer_ref_t refs[2] = {
      iree_hal_make_buffer_ref(input, 2, kByteLength),
      iree_hal_make_buffer_ref(output_buffer_, 0, kByteLength),
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
  IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
      command_buffer, executable_, iree_hal_executable_function_from_index(0),
      iree_hal_make_static_dispatch_config(1, 1, 1),
      iree_const_byte_span_empty(), {2, refs}, IREE_HAL_DISPATCH_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        SubmitCommandBufferAndWait(command_buffer));
  ExpectOutput(output_buffer_, {0, 0, 0, 0});
}

TEST_P(MetalMetallibDispatchTest, RecordedCommandBufferDispatch) {
  Ref<iree_hal_command_buffer_t> command_buffer;
  IREE_ASSERT_OK(CreateCommandBuffer(
      IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, IREE_HAL_COMMAND_CATEGORY_DISPATCH,
      /*binding_capacity=*/0, command_buffer.out()));
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
  IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
      command_buffer, executable_, iree_hal_executable_function_from_index(0),
      iree_hal_make_static_dispatch_config(1, 1, 1),
      iree_const_byte_span_empty(),
      DirectBindings(input_buffer_, output_buffer_),
      IREE_HAL_DISPATCH_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));
  IREE_ASSERT_OK(SubmitCommandBufferAndWait(command_buffer));
  ExpectOutput(output_buffer_);
}

TEST_P(MetalMetallibDispatchTest, RecordedCommandBufferBindingTable) {
  Ref<iree_hal_command_buffer_t> command_buffer;
  IREE_ASSERT_OK(CreateCommandBuffer(
      IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT, IREE_HAL_COMMAND_CATEGORY_DISPATCH,
      /*binding_capacity=*/2, command_buffer.out()));
  iree_hal_buffer_ref_t refs[2] = {
      iree_hal_make_indirect_buffer_ref(0, 0, kByteLength),
      iree_hal_make_indirect_buffer_ref(1, 0, kByteLength),
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
  IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
      command_buffer, executable_, iree_hal_executable_function_from_index(0),
      iree_hal_make_static_dispatch_config(1, 1, 1),
      iree_const_byte_span_empty(), {2, refs}, IREE_HAL_DISPATCH_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));

  // One recording replays against two binding tables.
  Ref<iree_hal_buffer_t> second_output;
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, second_output.out()));
  for (iree_hal_buffer_t* output :
       {output_buffer_.get(), second_output.get()}) {
    const iree_hal_buffer_binding_t entries[2] = {
        {input_buffer_, 0, kByteLength},
        {output, 0, kByteLength},
    };
    IREE_ASSERT_OK(SubmitCommandBufferAndWait(command_buffer, {2, entries}));
  }
  ExpectOutput(output_buffer_);
  ExpectOutput(second_output);
}

// fill -> dispatch -> copy chained by semaphores. Each later submission waits
// on a GPU signal that is committed but not yet retired.
TEST_P(MetalMetallibDispatchTest, QueueChainOrdersFillDispatchCopy) {
  Ref<iree_hal_buffer_t> staging;
  Ref<iree_hal_buffer_t> result;
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, staging.out()));
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, result.out()));
  SemaphoreList timeline(device_, {0}, {3});
  iree_hal_semaphore_t* semaphore = timeline.semaphores[0];
  uint64_t values[3] = {1, 2, 3};
  const iree_hal_semaphore_list_t signal1 = {1, &semaphore, &values[0]};
  const iree_hal_semaphore_list_t signal2 = {1, &semaphore, &values[1]};
  const iree_hal_semaphore_list_t signal3 = {1, &semaphore, &values[2]};

  const int32_t pattern = 0x7F;
  IREE_ASSERT_OK(iree_hal_queue_fill_linear(
      queue_, iree_hal_semaphore_list_empty(), signal1, input_buffer_, 0,
      kByteLength, &pattern, sizeof(pattern), nullptr,
      IREE_HAL_FILL_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_dispatch(
      queue_, signal1, signal2, executable_,
      iree_hal_executable_function_from_index(0),
      iree_hal_make_static_dispatch_config(1, 1, 1),
      iree_const_byte_span_empty(), DirectBindings(input_buffer_, staging),
      nullptr, IREE_HAL_DISPATCH_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_copy_linear(queue_, signal2, signal3, staging,
                                            0, result, 0, kByteLength, nullptr,
                                            IREE_HAL_COPY_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(signal3, iree_infinite_timeout(),
                                              IREE_ASYNC_WAIT_FLAG_NONE));
  ExpectOutput(result, {0x7F, 0x7F, 0x7F, 0x7F});
}

// A wait on a semaphore only the host will signal defers the submission until
// that signal arrives.
TEST_P(MetalMetallibDispatchTest, HostSignalReleasesDeferredDispatch) {
  SemaphoreList wait(device_, {0}, {1});
  SemaphoreList signal(device_, {0}, {1});
  IREE_ASSERT_OK(
      iree_hal_queue_dispatch(queue_, wait, signal, executable_,
                              iree_hal_executable_function_from_index(0),
                              iree_hal_make_static_dispatch_config(1, 1, 1),
                              iree_const_byte_span_empty(),
                              DirectBindings(input_buffer_, output_buffer_),
                              nullptr, IREE_HAL_DISPATCH_FLAG_NONE));
  CheckSemaphoreValue(signal.semaphores[0], 0);
  IREE_ASSERT_OK(iree_hal_semaphore_signal(wait.semaphores[0], 1, nullptr));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                              IREE_ASYNC_WAIT_FLAG_NONE));
  ExpectOutput(output_buffer_);
}

// A failed wait semaphore propagates its failure to the signal semaphores.
TEST_P(MetalMetallibDispatchTest, FailedWaitPropagates) {
  SemaphoreList wait(device_, {0}, {1});
  SemaphoreList signal(device_, {0}, {1});
  IREE_ASSERT_OK(
      iree_hal_queue_dispatch(queue_, wait, signal, executable_,
                              iree_hal_executable_function_from_index(0),
                              iree_hal_make_static_dispatch_config(1, 1, 1),
                              iree_const_byte_span_empty(),
                              DirectBindings(input_buffer_, output_buffer_),
                              nullptr, IREE_HAL_DISPATCH_FLAG_NONE));
  iree_hal_semaphore_fail(wait.semaphores[0],
                          iree_make_status(IREE_STATUS_DATA_LOSS, "producer"));
  iree_status_t status = iree_hal_semaphore_list_wait(
      signal, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE);
  EXPECT_FALSE(iree_status_is_ok(status));
  iree_status_free(status);
  ExpectOutput(output_buffer_, {0, 0, 0, 0});
}

TEST_P(MetalMetallibDispatchTest, CommandBufferFillCopyDispatch) {
  Ref<iree_hal_buffer_t> filled;
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, filled.out()));
  Ref<iree_hal_command_buffer_t> command_buffer;
  IREE_ASSERT_OK(CreateCommandBuffer(
      IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
      IREE_HAL_COMMAND_CATEGORY_DISPATCH | IREE_HAL_COMMAND_CATEGORY_TRANSFER,
      /*binding_capacity=*/0, command_buffer.out()));
  const uint16_t pattern = 0x0102;
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
  IREE_ASSERT_OK(iree_hal_command_buffer_fill_buffer_linear(
      command_buffer, iree_hal_make_buffer_ref(filled, 0, kByteLength),
      &pattern, sizeof(pattern), IREE_HAL_FILL_FLAG_NONE));
  IREE_ASSERT_OK(
      iree_hal_command_buffer_barrier(command_buffer, &kExecutionBarrier));
  IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
      command_buffer, executable_, iree_hal_executable_function_from_index(0),
      iree_hal_make_static_dispatch_config(1, 1, 1),
      iree_const_byte_span_empty(), DirectBindings(filled, output_buffer_),
      IREE_HAL_DISPATCH_FLAG_NONE));
  IREE_ASSERT_OK(
      iree_hal_command_buffer_barrier(command_buffer, &kExecutionBarrier));
  IREE_ASSERT_OK(iree_hal_command_buffer_copy_buffer_linear(
      command_buffer, iree_hal_make_buffer_ref(output_buffer_, 4, 8),
      iree_hal_make_buffer_ref(input_buffer_, 0, 8), IREE_HAL_COPY_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));
  IREE_ASSERT_OK(SubmitCommandBufferAndWait(command_buffer));
  const int32_t word = 0x01020102;
  ExpectOutput(output_buffer_, {word, word, word, word});
  ExpectOutput(input_buffer_, {word, word, 30, 400});
}

// Records two concurrent copies (input->a, input->b), a barrier, a->c, a
// barrier, and c->d: HAL command indices 0, 1, [2], 3, [4], 5.
static void RecordProfiledChain(iree_hal_command_buffer_t* command_buffer,
                                iree_hal_executable_t* executable,
                                iree_hal_buffer_t* input, iree_hal_buffer_t* a,
                                iree_hal_buffer_t* b, iree_hal_buffer_t* c,
                                iree_hal_buffer_t* d,
                                iree_device_size_t length) {
  auto dispatch = [&](iree_hal_buffer_t* source, iree_hal_buffer_t* target) {
    const iree_hal_buffer_ref_t refs[2] = {
        iree_hal_make_buffer_ref(source, 0, length),
        iree_hal_make_buffer_ref(target, 0, length),
    };
    IREE_ASSERT_OK(iree_hal_command_buffer_dispatch(
        command_buffer, executable, iree_hal_executable_function_from_index(0),
        iree_hal_make_static_dispatch_config(1, 1, 1),
        iree_const_byte_span_empty(), {2, refs}, IREE_HAL_DISPATCH_FLAG_NONE));
  };
  IREE_ASSERT_OK(iree_hal_command_buffer_begin(command_buffer));
  dispatch(input, a);
  dispatch(input, b);
  IREE_ASSERT_OK(
      iree_hal_command_buffer_barrier(command_buffer, &kExecutionBarrier));
  dispatch(a, c);
  IREE_ASSERT_OK(
      iree_hal_command_buffer_barrier(command_buffer, &kExecutionBarrier));
  dispatch(c, d);
  IREE_ASSERT_OK(iree_hal_command_buffer_end(command_buffer));
}

// Timestamps each barrier-separated wave: the two concurrent copies share a
// stage, and each stage starts no earlier than the previous one ended, which
// proves the fence replacing the barrier orders the split encoders.
TEST_P(MetalMetallibDispatchTest, DispatchProfilingTimesBarrierWaves) {
  Ref<iree_hal_buffer_t> a, b, c, d;
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, a.out()));
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, b.out()));
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, c.out()));
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, d.out()));
  Ref<iree_hal_command_buffer_t> command_buffer;
  IREE_ASSERT_OK(CreateCommandBuffer(
      IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_PROFILE_METADATA,
      IREE_HAL_COMMAND_CATEGORY_DISPATCH, /*binding_capacity=*/0,
      command_buffer.out()));
  RecordProfiledChain(command_buffer, executable_, input_buffer_, a, b, c, d,
                      kByteLength);

  TestProfileSink sink = {};
  TestProfileSinkInitialize(&sink);
  sink.expected_dispatch_flags =
      IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
  sink.expected_dispatch_command_indices = {0, 3, 5};
  DeviceProfilingScope profiling(device_);
  IREE_ASSERT_OK(profiling.Begin(IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS,
                                 TestProfileSinkAsBase(&sink)));
  IREE_ASSERT_OK(SubmitCommandBufferAndWait(command_buffer));
  IREE_ASSERT_OK(iree_hal_device_profiling_flush(device_));
  IREE_ASSERT_OK(profiling.End());

  ExpectOutput(b);
  ExpectOutput(d);
  EXPECT_EQ(1, sink.begin_count);
  EXPECT_EQ(1, sink.end_count);
  EXPECT_GE(sink.executable_metadata_count, 1);
  EXPECT_GE(sink.command_buffer_metadata_count, 1);
  ASSERT_EQ(3u, sink.dispatch_events.size());
  for (size_t i = 0; i < sink.dispatch_events.size(); ++i) {
    const iree_hal_profile_dispatch_event_t& event = sink.dispatch_events[i];
    EXPECT_LE(event.start_tick, event.end_tick);
    EXPECT_EQ(sink.dispatch_events[0].submission_id, event.submission_id);
    if (i > 0) {
      EXPECT_GE(event.start_tick, sink.dispatch_events[i - 1].end_tick)
          << "stage " << i << " overlapped the stage before its barrier";
    }
  }
  // Every command and both barriers are described for wave reconstruction.
  std::vector<uint32_t> dispatch_indices;
  std::vector<uint32_t> barrier_indices;
  for (const auto& operation : sink.command_operations) {
    if (operation.type == IREE_HAL_PROFILE_COMMAND_OPERATION_TYPE_DISPATCH) {
      dispatch_indices.push_back(operation.command_index);
    } else if (operation.type ==
               IREE_HAL_PROFILE_COMMAND_OPERATION_TYPE_BARRIER) {
      barrier_indices.push_back(operation.command_index);
    }
  }
  EXPECT_THAT(dispatch_indices, ContainerEq(std::vector<uint32_t>{0, 1, 3, 5}));
  EXPECT_THAT(barrier_indices, ContainerEq(std::vector<uint32_t>{2, 4}));
  EXPECT_FALSE(sink.write_after_end);
  ExpectDispatchEventsHaveClockMetadata(sink);

  // The spec advertises what the session just produced, and the device record
  // carries the tick rate the spec established.
  const iree_hal_device_timing_spec_t* timing =
      iree_hal_device_spec_timing(iree_hal_device_spec(device_));
  EXPECT_TRUE(iree_all_bits_set(
      timing->flags, IREE_HAL_DEVICE_TIMING_SPEC_FLAG_DISPATCH_EVENTS |
                         IREE_HAL_DEVICE_TIMING_SPEC_FLAG_HOST_CORRELATION));
  ASSERT_EQ(1u, sink.devices.size());
  if (iree_all_bits_set(timing->flags,
                        IREE_HAL_DEVICE_TIMING_SPEC_FLAG_DEVICE_TIMESTAMPS)) {
    EXPECT_TRUE(iree_all_bits_set(
        sink.devices[0].flags, IREE_HAL_PROFILE_DEVICE_FLAG_TIMESTAMP_FREQUENCY));
    EXPECT_EQ(timing->timestamp_frequency_hz,
              sink.devices[0].timestamp_frequency_hz);
  }
}

// LOOM_METAL_PROFILE_STAGE=command times every command in its own stage.
TEST_P(MetalMetallibDispatchTest, DispatchProfilingCommandStagesTimeEachKernel) {
  Ref<iree_hal_buffer_t> a, b, c, d;
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, a.out()));
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, b.out()));
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, c.out()));
  IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, d.out()));
  Ref<iree_hal_command_buffer_t> command_buffer;
  IREE_ASSERT_OK(CreateCommandBuffer(
      IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_PROFILE_METADATA,
      IREE_HAL_COMMAND_CATEGORY_DISPATCH, /*binding_capacity=*/0,
      command_buffer.out()));
  RecordProfiledChain(command_buffer, executable_, input_buffer_, a, b, c, d,
                      kByteLength);

  TestProfileSink sink = {};
  TestProfileSinkInitialize(&sink);
  sink.expected_dispatch_flags =
      IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
  sink.expected_dispatch_command_indices = {0, 1, 3, 5};
  setenv("LOOM_METAL_PROFILE_STAGE", "command", /*overwrite=*/1);
  DeviceProfilingScope profiling(device_);
  iree_status_t status =
      profiling.Begin(IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS,
                      TestProfileSinkAsBase(&sink));
  unsetenv("LOOM_METAL_PROFILE_STAGE");
  IREE_ASSERT_OK(status);
  IREE_ASSERT_OK(SubmitCommandBufferAndWait(command_buffer));
  IREE_ASSERT_OK(profiling.End());

  ExpectOutput(b);
  ExpectOutput(d);
  ASSERT_EQ(4u, sink.dispatch_events.size());
  for (size_t i = 1; i < sink.dispatch_events.size(); ++i) {
    EXPECT_GE(sink.dispatch_events[i].start_tick,
              sink.dispatch_events[i - 1].end_tick);
  }
}

// Unprofiled submissions after a session ends encode one encoder again and
// still produce correct results.
TEST_P(MetalMetallibDispatchTest, DispatchProfilingEndRestoresPlainEncoding) {
  TestProfileSink sink = {};
  TestProfileSinkInitialize(&sink);
  {
    DeviceProfilingScope profiling(device_);
    IREE_ASSERT_OK(
        profiling.Begin(IREE_HAL_DEVICE_PROFILING_DATA_DISPATCH_EVENTS,
                        TestProfileSinkAsBase(&sink)));
    IREE_ASSERT_OK(profiling.End());
  }
  EXPECT_EQ(0u, sink.dispatch_events.size());
  SemaphoreList signal(device_, {0}, {1});
  IREE_ASSERT_OK(iree_hal_queue_dispatch(
      queue_, iree_hal_semaphore_list_empty(), signal, executable_,
      iree_hal_executable_function_from_index(0),
      iree_hal_make_static_dispatch_config(1, 1, 1),
      iree_const_byte_span_empty(),
      DirectBindings(input_buffer_, output_buffer_), /*barriers=*/nullptr,
      IREE_HAL_DISPATCH_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                              IREE_ASYNC_WAIT_FLAG_NONE));
  ExpectOutput(output_buffer_);
}

CTS_REGISTER_TEST_SUITE_WITH_TAGS(MetalMetallibDispatchTest, {"metal"}, {});

}  // namespace iree::hal::cts
