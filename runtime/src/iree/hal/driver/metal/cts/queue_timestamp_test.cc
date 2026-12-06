// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Metal queue timestamps: ticks in the published nanosecond domain, written in
// queue order after their waits and before GPU work that waits on them,
// validated before acceptance, and never written when a dependency fails.

#include <time.h>

#include <array>
#include <cstdint>
#include <vector>

#include "iree/hal/cts/util/test_base.h"

namespace iree::hal::cts {

class MetalQueueTimestampTest : public CtsTestBase<> {
 protected:
  static constexpr iree_device_size_t kByteLength = 32;
  static constexpr uint32_t kGuard = 0xA57C99E1u;

  void SetUp() override {
    CtsTestBase::SetUp();
    if (HasFatalFailure() || IsSkipped()) {
      return;
    }
    queue_ = QueueForCommandCategories(IREE_HAL_COMMAND_CATEGORY_DISPATCH);
    ASSERT_NE(nullptr, queue_);
    IREE_ASSERT_OK(CreateZeroedDeviceBuffer(kByteLength, buffer_.out()));
  }

  void TearDown() override {
    buffer_.reset();
    CtsTestBase::TearDown();
  }

  // The published domain is mach_absolute_time in nanoseconds.
  static uint64_t HostNanoseconds() {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  }

  void FillGuard() {
    SemaphoreList filled(device_, {0}, {1});
    IREE_ASSERT_OK(iree_hal_queue_fill_linear(
        queue_, iree_hal_semaphore_list_empty(), filled, buffer_, 0,
        kByteLength, &kGuard, sizeof(kGuard), /*barriers=*/nullptr,
        IREE_HAL_FILL_FLAG_NONE));
    IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
        filled, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  }

  iree_hal_queue_t* queue_ = nullptr;
  Ref<iree_hal_buffer_t> buffer_;
};

TEST_P(MetalQueueTimestampTest, PublishesNanosecondDomain) {
  const iree_hal_queue_family_spec_t* family =
      iree_hal_queue_family_spec(iree_hal_queue_family(queue_));
  EXPECT_EQ(1000000000ull, family->timestamp_frequency_hz);
  EXPECT_EQ(64u, family->timestamp_valid_bits);
  const iree_hal_device_timing_spec_t* timing =
      iree_hal_device_spec_timing(iree_hal_device_spec(device_));
  EXPECT_TRUE(iree_all_bits_set(
      timing->flags, IREE_HAL_DEVICE_TIMING_SPEC_FLAG_DEVICE_TIMESTAMPS));
  EXPECT_EQ(family->timestamp_frequency_hz, timing->timestamp_frequency_hz);
  EXPECT_EQ(family->timestamp_valid_bits, timing->timestamp_valid_bits);
}

// Two timestamps around a GPU fill are ordered, bracket the fill and fall
// inside the host clock interval that encloses the whole chain.
TEST_P(MetalQueueTimestampTest, OrderedTicksMatchHostClock) {
  const uint64_t host_begin = HostNanoseconds();
  SemaphoreList chain(device_, {0}, {3});
  iree_hal_semaphore_t* semaphore = chain.semaphores[0];
  uint64_t values[3] = {1, 2, 3};
  iree_hal_semaphore_list_t after_first = {1, &semaphore, &values[0]};
  iree_hal_semaphore_list_t after_fill = {1, &semaphore, &values[1]};
  iree_hal_semaphore_list_t after_second = {1, &semaphore, &values[2]};
  IREE_ASSERT_OK(iree_hal_queue_timestamp(
      queue_, iree_hal_semaphore_list_empty(), after_first, buffer_, 0,
      /*barriers=*/nullptr, IREE_HAL_TIMESTAMP_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_fill_linear(
      queue_, after_first, after_fill, buffer_, 16, 16, &kGuard,
      sizeof(kGuard), /*barriers=*/nullptr, IREE_HAL_FILL_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_timestamp(queue_, after_fill, after_second,
                                          buffer_, 8, /*barriers=*/nullptr,
                                          IREE_HAL_TIMESTAMP_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      after_second, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  const uint64_t host_end = HostNanoseconds();
  const std::vector<uint64_t> words = ReadBufferData<uint64_t>(buffer_);
  ASSERT_EQ(4u, words.size());
  EXPECT_LE(host_begin, words[0]);
  EXPECT_LE(words[0], words[1]);
  EXPECT_LE(words[1], host_end);
  EXPECT_EQ(UINT64_C(0xA57C99E1A57C99E1), words[2]);
  EXPECT_EQ(UINT64_C(0xA57C99E1A57C99E1), words[3]);
}

// Timestamps queued behind committed GPU work publish committed signals, so GPU
// work queued behind them is encoded before the host writes the ticks. The
// copy must still observe both ticks.
TEST_P(MetalQueueTimestampTest, GpuWorkAfterTimestampsReadsTheirTicks) {
  const uint64_t host_begin = HostNanoseconds();
  SemaphoreList chain(device_, {0}, {4});
  iree_hal_semaphore_t* semaphore = chain.semaphores[0];
  uint64_t values[4] = {1, 2, 3, 4};
  iree_hal_semaphore_list_t after_fill = {1, &semaphore, &values[0]};
  iree_hal_semaphore_list_t after_first = {1, &semaphore, &values[1]};
  iree_hal_semaphore_list_t after_second = {1, &semaphore, &values[2]};
  iree_hal_semaphore_list_t after_copy = {1, &semaphore, &values[3]};
  IREE_ASSERT_OK(iree_hal_queue_fill_linear(
      queue_, iree_hal_semaphore_list_empty(), after_fill, buffer_, 16, 16,
      &kGuard, sizeof(kGuard), /*barriers=*/nullptr, IREE_HAL_FILL_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_timestamp(queue_, after_fill, after_first,
                                          buffer_, 0, /*barriers=*/nullptr,
                                          IREE_HAL_TIMESTAMP_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_timestamp(queue_, after_first, after_second,
                                          buffer_, 8, /*barriers=*/nullptr,
                                          IREE_HAL_TIMESTAMP_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_queue_copy_linear(
      queue_, after_second, after_copy, buffer_, 0, buffer_, 16, 16,
      /*barriers=*/nullptr, IREE_HAL_COPY_FLAG_NONE));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
      after_copy, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  const uint64_t host_end = HostNanoseconds();
  const std::vector<uint64_t> words = ReadBufferData<uint64_t>(buffer_);
  ASSERT_EQ(4u, words.size());
  EXPECT_LE(host_begin, words[0]);
  EXPECT_LE(words[0], words[1]);
  EXPECT_LE(words[1], host_end);
  EXPECT_EQ(words[0], words[2]);
  EXPECT_EQ(words[1], words[3]);
}

TEST_P(MetalQueueTimestampTest, RejectsInvalidTargetBeforeQueueAcceptance) {
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      iree_hal_queue_timestamp(queue_, iree_hal_semaphore_list_empty(),
                               iree_hal_semaphore_list_empty(), buffer_,
                               kByteLength, nullptr, 0));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_queue_timestamp(queue_, iree_hal_semaphore_list_empty(),
                               iree_hal_semaphore_list_empty(), buffer_, 4,
                               nullptr, 0));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      iree_hal_queue_timestamp(queue_, iree_hal_semaphore_list_empty(),
                               iree_hal_semaphore_list_empty(), buffer_, 0,
                               nullptr, 1));
  SemaphoreList done(device_, {0}, {1});
  IREE_ASSERT_OK(iree_hal_queue_timestamp(queue_,
                                          iree_hal_semaphore_list_empty(),
                                          done, buffer_, 24, nullptr, 0));
  IREE_ASSERT_OK(iree_hal_semaphore_list_wait(done, iree_infinite_timeout(),
                                              IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_NE(0u, ReadBufferData<uint64_t>(buffer_)[3]);
}

TEST_P(MetalQueueTimestampTest, FailedDependencyPreservesTarget) {
  FillGuard();
  ASSERT_FALSE(HasFatalFailure());
  SemaphoreList gate(device_, {0}, {1});
  SemaphoreList done(device_, {0}, {1});
  IREE_ASSERT_OK(iree_hal_queue_timestamp(queue_, gate, done, buffer_, 8,
                                          nullptr, 0));
  iree_hal_semaphore_fail(gate.semaphores[0],
                          iree_status_from_code(IREE_STATUS_ABORTED));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_semaphore_list_wait(done, iree_infinite_timeout(),
                                   IREE_ASYNC_WAIT_FLAG_NONE));
  for (uint64_t word : ReadBufferData<uint64_t>(buffer_)) {
    EXPECT_EQ(UINT64_C(0xA57C99E1A57C99E1), word);
  }
}

CTS_REGISTER_TEST_SUITE_WITH_TAGS(MetalQueueTimestampTest, {"metal"}, {});

}  // namespace iree::hal::cts
