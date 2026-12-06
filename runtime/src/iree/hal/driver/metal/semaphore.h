// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_METAL_SEMAPHORE_H_
#define IREE_HAL_DRIVER_METAL_SEMAPHORE_H_

#import <Metal/Metal.h>

#include "iree/async/semaphore.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Creates a timeline semaphore backed by an iree_async_semaphore_t (host
// timeline, timepoints, and failure propagation) paired with an
// MTLSharedEvent mirroring the timeline for GPU-side waits and signals.
//
// Queue submissions encode encodeSignalEvent:value: for signals and, when a
// prior submission on the same MTLDevice has already committed a signal of the
// awaited value, encodeWaitForEvent:value: instead of a host-side wait.
// Completion handlers advance the host timeline. Host signals raise the shared
// event and failures raise it to UINT64_MAX, releasing every GPU waiter.
iree_status_t iree_hal_metal_semaphore_create(
    id<MTLDevice> device, iree_async_proactor_t* proactor,
    uint64_t initial_value, iree_hal_semaphore_flags_t flags,
    iree_allocator_t host_allocator, iree_hal_semaphore_t** out_semaphore);

// Returns true if |semaphore| is a Metal semaphore.
bool iree_hal_metal_semaphore_isa(iree_hal_semaphore_t* semaphore);

// Returns true if |semaphore| is a Metal semaphore created on |device|.
bool iree_hal_metal_semaphore_is_on_device(iree_hal_semaphore_t* semaphore,
                                           id<MTLDevice> device);

// Returns the borrowed shared event of a Metal |semaphore|.
id<MTLSharedEvent> iree_hal_metal_semaphore_event(
    iree_hal_semaphore_t* semaphore);

// Returns true when |semaphore| is a Metal semaphore of |device| with a
// committed signal of at least |value|: one its producer will publish (or fail)
// without depending on any later submission. See queue_policy.h.
bool iree_hal_metal_semaphore_has_committed_signal(
    iree_hal_semaphore_t* semaphore, id<MTLDevice> device, uint64_t value);

// Records that a signal of |value| has been committed. No-op for non-Metal
// semaphores.
void iree_hal_metal_semaphore_mark_committed_signal(
    iree_hal_semaphore_t* semaphore, uint64_t value);

// Releases GPU waiters on |value| after a committed GPU signal could not run
// (failed command buffer). The host timeline must already be failed or
// signaled.
void iree_hal_metal_semaphore_release_gpu_waiters(
    iree_hal_semaphore_t* semaphore, uint64_t value);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_METAL_SEMAPHORE_H_
