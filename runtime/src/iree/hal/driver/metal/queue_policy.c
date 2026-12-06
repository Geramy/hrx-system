// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/queue_policy.h"

iree_hal_metal_wait_action_t iree_hal_metal_queue_wait_action(
    iree_hal_metal_queue_op_type_t type,
    iree_hal_metal_wait_readiness_t readiness) {
  switch (readiness) {
    case IREE_HAL_METAL_WAIT_READY:
      return IREE_HAL_METAL_WAIT_ACTION_ISSUE;
    case IREE_HAL_METAL_WAIT_DEFER:
      return IREE_HAL_METAL_WAIT_ACTION_DEFER;
    case IREE_HAL_METAL_WAIT_ENCODABLE:
      break;
  }
  switch (type) {
    case IREE_HAL_METAL_QUEUE_OP_GPU:
    case IREE_HAL_METAL_QUEUE_OP_BARRIER:
    case IREE_HAL_METAL_QUEUE_OP_ALLOCA:
    case IREE_HAL_METAL_QUEUE_OP_DEALLOCA:
      return IREE_HAL_METAL_WAIT_ACTION_ENCODE;
    case IREE_HAL_METAL_QUEUE_OP_HOST_FILE:
    case IREE_HAL_METAL_QUEUE_OP_HOST_TRANSFER:
    case IREE_HAL_METAL_QUEUE_OP_HOST_TIMESTAMP:
      return IREE_HAL_METAL_WAIT_ACTION_DEFER_COMMITTED;
    case IREE_HAL_METAL_QUEUE_OP_HOST_CALL:
      return IREE_HAL_METAL_WAIT_ACTION_DEFER;
  }
  return IREE_HAL_METAL_WAIT_ACTION_DEFER;
}
