// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_METAL_COMMAND_BUFFER_H_
#define IREE_HAL_DRIVER_METAL_COMMAND_BUFFER_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/metal/recording.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Creates a command buffer that records into a portable command list. Each
// queue execution replays the list into one MTLCommandBuffer with a single
// concurrent compute encoder; recorded barriers become buffer-scope memory
// barriers.
iree_status_t iree_hal_metal_command_buffer_create(
    iree_arena_block_pool_t* block_pool,
    const iree_hal_queue_family_t* queue_family,
    iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t command_categories,
    iree_host_size_t binding_capacity, iree_allocator_t host_allocator,
    iree_hal_command_buffer_t** out_command_buffer);

// Returns true if |command_buffer| is a Metal command buffer.
bool iree_hal_metal_command_buffer_isa(
    iree_hal_command_buffer_t* command_buffer);

// Returns the recording of a Metal command buffer. Valid after end().
const iree_hal_metal_recording_t* iree_hal_metal_command_buffer_recording(
    iree_hal_command_buffer_t* command_buffer);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_METAL_COMMAND_BUFFER_H_
