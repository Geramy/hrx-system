// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_METAL_QUEUE_POLICY_H_
#define IREE_HAL_DRIVER_METAL_QUEUE_POLICY_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

//===----------------------------------------------------------------------===//
// Metal queue wait policy
//===----------------------------------------------------------------------===//
//
// Decides who resolves the waits of a queue operation: the submitting thread,
// the GPU (encoded MTLSharedEvent waits), or the host proactor. The policy
// changes only who waits and when work is encoded; every operation's signals
// still follow all of its waits.
//
// A signal value is "committed" when the operation producing it will signal it
// (or fail its semaphore) without depending on any later submission. The GPU
// may wait only on committed values: a GPU wait on anything else could block
// the command queue on work that is itself queued behind the wait. Values are
// committed when
//  - a command buffer encoding the signal is committed (GPU operations,
//    barriers and allocation transactions whose waits are encodable), or
//  - a bounded host operation (file, transfer or timestamp) whose waits are
//    all reached or committed is accepted: it runs as soon as those waits are
//    reached, and its host signal (or failure) raises the shared event.
// Host calls and allocations that may wait on pool capacity are unbounded and
// never commit a signal they have not yet produced.

// Kinds of queue operation records.
typedef enum iree_hal_metal_queue_op_type_e {
  IREE_HAL_METAL_QUEUE_OP_BARRIER = 0,
  IREE_HAL_METAL_QUEUE_OP_GPU,
  IREE_HAL_METAL_QUEUE_OP_HOST_TRANSFER,
  IREE_HAL_METAL_QUEUE_OP_HOST_CALL,
  IREE_HAL_METAL_QUEUE_OP_ALLOCA,
  IREE_HAL_METAL_QUEUE_OP_DEALLOCA,
  IREE_HAL_METAL_QUEUE_OP_HOST_FILE,
  // Queue timestamp: the host samples the GPU clock into the target buffer.
  // Unlike a host call it runs no caller code and cannot block.
  IREE_HAL_METAL_QUEUE_OP_HOST_TIMESTAMP,
} iree_hal_metal_queue_op_type_t;

// State of an operation's waits at submission.
typedef enum iree_hal_metal_wait_readiness_e {
  // Every wait is satisfied on the host.
  IREE_HAL_METAL_WAIT_READY = 0,
  // Unsatisfied waits all have committed signals on this device.
  IREE_HAL_METAL_WAIT_ENCODABLE,
  // At least one wait must be resolved on the host first.
  IREE_HAL_METAL_WAIT_DEFER,
} iree_hal_metal_wait_readiness_t;

typedef enum iree_hal_metal_wait_action_e {
  // Issue now on the submitting thread; no wait remains.
  IREE_HAL_METAL_WAIT_ACTION_ISSUE = 0,
  // Issue now as a command buffer that encodes the waits as GPU event waits.
  IREE_HAL_METAL_WAIT_ACTION_ENCODE,
  // Resolve the waits on the host proactor, and publish the operation's
  // signals as committed once it is accepted.
  IREE_HAL_METAL_WAIT_ACTION_DEFER_COMMITTED,
  // Resolve the waits on the host proactor.
  IREE_HAL_METAL_WAIT_ACTION_DEFER,
} iree_hal_metal_wait_action_t;

// Returns how an operation of |type| whose waits classified as |readiness| is
// submitted.
iree_hal_metal_wait_action_t iree_hal_metal_queue_wait_action(
    iree_hal_metal_queue_op_type_t type,
    iree_hal_metal_wait_readiness_t readiness);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_METAL_QUEUE_POLICY_H_
