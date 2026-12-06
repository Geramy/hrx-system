// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_METAL_QUEUE_H_
#define IREE_HAL_DRIVER_METAL_QUEUE_H_

#import <Metal/Metal.h>

#include "iree/async/frontier.h"
#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "iree/base/threading/mutex.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/metal/builtins.h"
#include "iree/hal/driver/metal/journal.h"
#include "iree/hal/driver/metal/profile.h"

typedef struct iree_async_proactor_t iree_async_proactor_t;
typedef struct iree_async_frontier_tracker_t iree_async_frontier_tracker_t;
typedef struct iree_hal_metal_queue_profile_t iree_hal_metal_queue_profile_t;

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// One HAL queue backed by one MTLCommandQueue.
//
// GPU work (dispatch, fill, copy, update, command buffer execution) is encoded
// into one MTLCommandBuffer per submission with a single concurrent compute
// encoder. Waits that are already satisfied on the host are dropped; waits on
// Metal semaphores of this device whose signal is committed (queue_policy.h)
// become encodeWaitForEvent:value:. Any other wait defers the submission to
// the proactor until the host timeline satisfies it. Signals are encoded as
// encodeSignalEvent:value: and published to the host timeline by the command
// buffer completion handler.
//
// Barriers and allocation transactions whose waits are encodable order their
// signals behind those waits on the GPU with a command buffer holding only the
// event waits and signals. An allocation acquires and commits its backing on
// the submitting thread first, so later submissions can encode against it; a
// deallocation returns its storage from that command buffer's completion
// handler, once the waits retired.
//
// Host work (upload/download transfers, host calls, file transfers, and the
// remaining barriers and allocation transactions) executes on the submitting
// thread when its waits are satisfied and on the proactor thread otherwise.
// Transfers and file transfers whose waits are all committed publish their own
// signals as committed when accepted.
typedef struct iree_hal_metal_queue_t {
  // Exact HAL queue resource. Must be at offset zero.
  iree_hal_queue_t base;
  iree_allocator_t host_allocator;
  // Retained Metal device and command queue.
  id<MTLDevice> device;
  id<MTLCommandQueue> command_queue;
  // Borrowed from the device.
  const iree_hal_metal_builtins_t* builtins;
  iree_hal_slab_provider_t* slab_provider;
  iree_hal_device_t* hal_device;
  iree_async_proactor_t* proactor;
  // Submission journal borrowed from the device, or NULL when journaling is
  // off.
  iree_hal_metal_journal_t* journal;
  // Shared frontier tracker assigned by topology, or NULL.
  iree_async_frontier_tracker_t* frontier_tracker;
  iree_async_axis_t axis;
  iree_atomic_int64_t epoch;
  // Committed command buffers whose completion handlers have not finished.
  iree_atomic_int32_t gpu_inflight_count;
  // Storage for submission records and transient recordings.
  iree_arena_block_pool_t block_pool;
  // Orders commit with committed-signal publication so a later submission
  // never encodes a GPU wait ahead of its producer.
  iree_slim_mutex_t commit_mutex;
  // Active profiling session, or NULL. Installed and removed while no work is
  // in flight (the HAL profiling contract), so submission reads it unlocked.
  iree_hal_metal_queue_profile_t* profile;
} iree_hal_metal_queue_t;

iree_status_t iree_hal_metal_queue_initialize(
    const iree_hal_queue_family_t* queue_family, iree_hal_device_t* hal_device,
    id<MTLDevice> device, id<MTLResidencySet> residency_set,
    const iree_hal_metal_builtins_t* builtins,
    iree_hal_slab_provider_t* slab_provider, iree_async_proactor_t* proactor,
    iree_hal_metal_journal_t* journal, iree_allocator_t host_allocator,
    iree_hal_metal_queue_t* out_queue);

void iree_hal_metal_queue_deinitialize(iree_hal_metal_queue_t* queue);

// Returns the timestamp counter set |device| samples at encoder boundaries, or
// nil when dispatch profiling is unavailable on it.
id<MTLCounterSet> iree_hal_metal_stage_timestamp_counter_set(id<MTLDevice> device);

// Starts timing submissions for |recorder|, which the device owns and keeps
// alive until iree_hal_metal_queue_profiling_end. Fails with UNIMPLEMENTED when
// the device cannot sample timestamps at encoder boundaries.
iree_status_t iree_hal_metal_queue_profiling_begin(
    iree_hal_metal_queue_t* queue, iree_hal_metal_profile_recorder_t* recorder,
    iree_hal_metal_profile_stage_mode_t stage_mode);

// Stops timing submissions and releases session resources. No profiled work
// may be in flight.
void iree_hal_metal_queue_profiling_end(iree_hal_metal_queue_t* queue);

// Exposed for the device to create command buffers sharing queue storage.
static inline iree_arena_block_pool_t* iree_hal_metal_queue_block_pool(
    iree_hal_metal_queue_t* queue) {
  return &queue->block_pool;
}

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_METAL_QUEUE_H_
