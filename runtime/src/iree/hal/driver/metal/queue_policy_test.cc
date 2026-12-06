// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/queue_policy.h"

#include "iree/testing/gtest.h"

namespace {

constexpr iree_hal_metal_queue_op_type_t kAllTypes[] = {
    IREE_HAL_METAL_QUEUE_OP_BARRIER,
    IREE_HAL_METAL_QUEUE_OP_GPU,
    IREE_HAL_METAL_QUEUE_OP_HOST_TRANSFER,
    IREE_HAL_METAL_QUEUE_OP_HOST_CALL,
    IREE_HAL_METAL_QUEUE_OP_ALLOCA,
    IREE_HAL_METAL_QUEUE_OP_DEALLOCA,
    IREE_HAL_METAL_QUEUE_OP_HOST_FILE,
    IREE_HAL_METAL_QUEUE_OP_HOST_TIMESTAMP,
};

TEST(QueuePolicyTest, ReadyWaitsIssueInline) {
  for (iree_hal_metal_queue_op_type_t type : kAllTypes) {
    EXPECT_EQ(iree_hal_metal_queue_wait_action(type, IREE_HAL_METAL_WAIT_READY),
              IREE_HAL_METAL_WAIT_ACTION_ISSUE)
        << "type " << type;
  }
}

// A wait without a committed producer is never handed to the GPU, and nothing
// waiting on it may promise its own signals.
TEST(QueuePolicyTest, UncommittedWaitsDeferToTheHost) {
  for (iree_hal_metal_queue_op_type_t type : kAllTypes) {
    EXPECT_EQ(iree_hal_metal_queue_wait_action(type, IREE_HAL_METAL_WAIT_DEFER),
              IREE_HAL_METAL_WAIT_ACTION_DEFER)
        << "type " << type;
  }
}

// GPU work, barriers and allocation transactions order their signals behind
// committed waits on the GPU instead of a host round trip.
TEST(QueuePolicyTest, CommittedWaitsEncodeForDeviceOrderedOperations) {
  for (iree_hal_metal_queue_op_type_t type :
       {IREE_HAL_METAL_QUEUE_OP_GPU, IREE_HAL_METAL_QUEUE_OP_BARRIER,
        IREE_HAL_METAL_QUEUE_OP_ALLOCA, IREE_HAL_METAL_QUEUE_OP_DEALLOCA}) {
    EXPECT_EQ(
        iree_hal_metal_queue_wait_action(type, IREE_HAL_METAL_WAIT_ENCODABLE),
        IREE_HAL_METAL_WAIT_ACTION_ENCODE)
        << "type " << type;
  }
}

// Bounded host operations still wait on the host, but their signals become
// committed so later GPU work is encoded and committed ahead of them.
TEST(QueuePolicyTest, BoundedHostOperationsCommitTheirSignals) {
  for (iree_hal_metal_queue_op_type_t type :
       {IREE_HAL_METAL_QUEUE_OP_HOST_FILE,
        IREE_HAL_METAL_QUEUE_OP_HOST_TRANSFER,
        IREE_HAL_METAL_QUEUE_OP_HOST_TIMESTAMP}) {
    EXPECT_EQ(
        iree_hal_metal_queue_wait_action(type, IREE_HAL_METAL_WAIT_ENCODABLE),
        IREE_HAL_METAL_WAIT_ACTION_DEFER_COMMITTED)
        << "type " << type;
  }
}

// A host call may block or signal later from its own callback; a GPU wait on
// its signal could hold the command queue forever.
TEST(QueuePolicyTest, HostCallsNeverCommitTheirSignals) {
  EXPECT_EQ(iree_hal_metal_queue_wait_action(IREE_HAL_METAL_QUEUE_OP_HOST_CALL,
                                             IREE_HAL_METAL_WAIT_ENCODABLE),
            IREE_HAL_METAL_WAIT_ACTION_DEFER);
}

}  // namespace
