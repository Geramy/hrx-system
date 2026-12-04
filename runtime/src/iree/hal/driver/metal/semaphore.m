// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/semaphore.h"

typedef struct iree_hal_metal_semaphore_t {
  // Host timeline. Must be at offset zero.
  iree_async_semaphore_t async;
  // Retained device owning |event|.
  id<MTLDevice> device;
  // Retained GPU-visible mirror of the timeline.
  id<MTLSharedEvent> event;
  // Largest value whose GPU signal has been committed to a command queue.
  iree_atomic_int64_t committed_signal_value;
} iree_hal_metal_semaphore_t;

static const iree_hal_semaphore_vtable_t iree_hal_metal_semaphore_vtable;

static iree_hal_metal_semaphore_t* iree_hal_metal_semaphore_cast(iree_hal_semaphore_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_metal_semaphore_vtable);
  return (iree_hal_metal_semaphore_t*)base_value;
}

iree_status_t iree_hal_metal_semaphore_create(id<MTLDevice> device, iree_async_proactor_t* proactor,
                                              uint64_t initial_value,
                                              iree_hal_semaphore_flags_t flags,
                                              iree_allocator_t host_allocator,
                                              iree_hal_semaphore_t** out_semaphore) {
  (void)flags;
  IREE_ASSERT_ARGUMENT(proactor);
  IREE_ASSERT_ARGUMENT(out_semaphore);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_semaphore = NULL;

  id<MTLSharedEvent> event = [device newSharedEvent];
  if (!event) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "Metal failed to create a shared event");
  }
  event.signaledValue = initial_value;

  iree_hal_metal_semaphore_t* semaphore = NULL;
  iree_host_size_t frontier_offset = 0, total_size = 0;
  iree_status_t status = iree_async_semaphore_layout(sizeof(*semaphore), /*frontier_capacity=*/1,
                                                     &frontier_offset, &total_size);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(host_allocator, total_size, (void**)&semaphore);
  }
  if (!iree_status_is_ok(status)) {
    [event release];
    IREE_TRACE_ZONE_END(z0);
    return status;
  }
  iree_async_semaphore_initialize(
      (const iree_async_semaphore_vtable_t*)&iree_hal_metal_semaphore_vtable, proactor,
      initial_value, frontier_offset, /*frontier_capacity=*/1, host_allocator, &semaphore->async);
  semaphore->device = [device retain];
  semaphore->event = event;
  iree_atomic_store(&semaphore->committed_signal_value, (int64_t)initial_value,
                    iree_memory_order_relaxed);
  *out_semaphore = iree_hal_semaphore_cast(&semaphore->async);
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

bool iree_hal_metal_semaphore_isa(iree_hal_semaphore_t* semaphore) {
  return iree_hal_resource_is(semaphore, &iree_hal_metal_semaphore_vtable);
}

bool iree_hal_metal_semaphore_is_on_device(iree_hal_semaphore_t* semaphore, id<MTLDevice> device) {
  return iree_hal_metal_semaphore_isa(semaphore) &&
         iree_hal_metal_semaphore_cast(semaphore)->device == device;
}

id<MTLSharedEvent> iree_hal_metal_semaphore_event(iree_hal_semaphore_t* semaphore) {
  return iree_hal_metal_semaphore_cast(semaphore)->event;
}

bool iree_hal_metal_semaphore_has_committed_signal(iree_hal_semaphore_t* base_semaphore,
                                                   id<MTLDevice> device, uint64_t value) {
  if (!iree_hal_metal_semaphore_isa(base_semaphore)) {
    return false;
  }
  iree_hal_metal_semaphore_t* semaphore = iree_hal_metal_semaphore_cast(base_semaphore);
  if (semaphore->device != device) {
    return false;
  }
  return (uint64_t)iree_atomic_load(&semaphore->committed_signal_value,
                                    iree_memory_order_acquire) >= value;
}

void iree_hal_metal_semaphore_mark_committed_signal(iree_hal_semaphore_t* base_semaphore,
                                                    uint64_t value) {
  if (!iree_hal_metal_semaphore_isa(base_semaphore)) {
    return;
  }
  iree_hal_metal_semaphore_t* semaphore = iree_hal_metal_semaphore_cast(base_semaphore);
  int64_t current = iree_atomic_load(&semaphore->committed_signal_value, iree_memory_order_relaxed);
  while ((uint64_t)current < value &&
         !iree_atomic_compare_exchange_weak(&semaphore->committed_signal_value, &current,
                                            (int64_t)value, iree_memory_order_acq_rel,
                                            iree_memory_order_relaxed)) {
  }
}

static void iree_hal_metal_semaphore_raise_event(iree_hal_metal_semaphore_t* semaphore,
                                                 uint64_t value) {
  // Timeline values only move forward; never lower a value the GPU or another
  // host signal already published.
  if (semaphore->event.signaledValue < value) {
    semaphore->event.signaledValue = value;
  }
}

void iree_hal_metal_semaphore_release_gpu_waiters(iree_hal_semaphore_t* base_semaphore,
                                                  uint64_t value) {
  if (!iree_hal_metal_semaphore_isa(base_semaphore)) {
    return;
  }
  iree_hal_metal_semaphore_raise_event(iree_hal_metal_semaphore_cast(base_semaphore), value);
}

static void iree_hal_metal_semaphore_destroy(iree_async_semaphore_t* base_semaphore) {
  iree_hal_metal_semaphore_t* semaphore =
      iree_hal_metal_semaphore_cast(iree_hal_semaphore_cast(base_semaphore));
  iree_allocator_t host_allocator = semaphore->async.allocator;
  IREE_TRACE_ZONE_BEGIN(z0);
  [semaphore->event release];
  [semaphore->device release];
  iree_async_semaphore_deinitialize(&semaphore->async);
  iree_allocator_free(host_allocator, semaphore);
  IREE_TRACE_ZONE_END(z0);
}

static uint64_t iree_hal_metal_semaphore_query(iree_async_semaphore_t* base_semaphore) {
  iree_status_t failure =
      (iree_status_t)iree_atomic_load(&base_semaphore->failure_status, iree_memory_order_acquire);
  if (IREE_UNLIKELY(!iree_status_is_ok(failure))) {
    return iree_hal_status_as_semaphore_failure(failure);
  }
  return (uint64_t)iree_atomic_load(&base_semaphore->timeline_value, iree_memory_order_acquire);
}

static iree_status_t iree_hal_metal_semaphore_signal(iree_async_semaphore_t* base_semaphore,
                                                     uint64_t value,
                                                     const iree_async_frontier_t* frontier) {
  iree_hal_metal_semaphore_t* semaphore =
      iree_hal_metal_semaphore_cast(iree_hal_semaphore_cast(base_semaphore));
  IREE_RETURN_IF_ERROR(iree_async_semaphore_advance_timeline(base_semaphore, value, frontier));
  iree_hal_metal_semaphore_raise_event(semaphore, value);
  iree_async_semaphore_dispatch_timepoints(base_semaphore, value);
  return iree_ok_status();
}

static void iree_hal_metal_semaphore_on_fail(iree_async_semaphore_t* base_semaphore,
                                             iree_status_code_t status_code) {
  (void)status_code;
  // Release every GPU waiter; their submissions observe the failure when they
  // retire and propagate it instead of signaling.
  iree_hal_metal_semaphore_raise_event(
      iree_hal_metal_semaphore_cast(iree_hal_semaphore_cast(base_semaphore)), UINT64_MAX);
}

static iree_status_t iree_hal_metal_semaphore_wait(iree_hal_semaphore_t* base_semaphore,
                                                   uint64_t value, iree_timeout_t timeout,
                                                   iree_async_wait_flags_t flags) {
  iree_async_semaphore_t* async_semaphore = (iree_async_semaphore_t*)base_semaphore;
  iree_status_t failure =
      (iree_status_t)iree_atomic_load(&async_semaphore->failure_status, iree_memory_order_acquire);
  if (IREE_UNLIKELY(!iree_status_is_ok(failure))) {
    return iree_status_from_code(iree_status_code(failure));
  }
  uint64_t current_value =
      (uint64_t)iree_atomic_load(&async_semaphore->timeline_value, iree_memory_order_acquire);
  if (current_value >= value) {
    return iree_ok_status();
  }
  if (iree_timeout_is_immediate(timeout)) {
    return iree_status_from_code(IREE_STATUS_DEADLINE_EXCEEDED);
  }
  return iree_async_semaphore_multi_wait(IREE_ASYNC_WAIT_MODE_ALL, &async_semaphore, &value,
                                         /*count=*/1, timeout, flags, iree_allocator_system());
}

static const iree_hal_semaphore_vtable_t iree_hal_metal_semaphore_vtable = {
    .async =
        {
            .destroy = iree_hal_metal_semaphore_destroy,
            .query = iree_hal_metal_semaphore_query,
            .signal = iree_hal_metal_semaphore_signal,
            .on_fail = iree_hal_metal_semaphore_on_fail,
        },
    .wait = iree_hal_metal_semaphore_wait,
};
