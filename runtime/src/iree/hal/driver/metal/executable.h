// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_METAL_EXECUTABLE_H_
#define IREE_HAL_DRIVER_METAL_EXECUTABLE_H_

#import <Metal/Metal.h>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/metal/executable_format.h"
#include "iree/hal/memory/slab_provider.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// HAL executable target family and keys accepted by the Metal driver.
#define IREE_HAL_METAL_EXECUTABLE_TARGET_FAMILY "metal"
// MSL source compiled by the driver at load time.
#define IREE_HAL_METAL_EXECUTABLE_TARGET_KEY "msl3.2+bda"
// Precompiled AIR 2.8 metallib loaded without a source compiler.
#define IREE_HAL_METAL_EXECUTABLE_TARGET_KEY_METALLIB "air2.8+bda"

// One compiled export.
typedef struct iree_hal_metal_pipeline_t {
  // Retained compute pipeline state.
  id<MTLComputePipelineState> pipeline_state;
  // Parsed dispatch metadata (name and tables borrowed from the executable).
  const iree_hal_metal_export_metadata_t* metadata;
  // Byte length of the buffer(0) push block: root, inline constants and the
  // workgroup storage pool descriptor.
  uint32_t push_block_length;
  // Retained resident pool backing workgroup storage beyond threadgroup
  // memory, or nil when the export keeps it in threadgroup memory. Every
  // dispatch of the export shares the pool: workgroups claim slots atomically,
  // so concurrent dispatches need no further coordination.
  id<MTLBuffer> workgroup_storage_pool;
  // Descriptor of |workgroup_storage_pool| written into each push block.
  iree_hal_metal_workgroup_storage_pool_descriptor_t
      workgroup_storage_pool_descriptor;
} iree_hal_metal_pipeline_t;

// Work-items one Apple GPU core keeps resident at most. Measured on an M5 Max
// (40 cores) with a minimal-register kernel: 117 threadgroups of 1024
// work-items were simultaneously resident (2.9 per core), and smaller
// threadgroups stayed below 3072 work-items per core. Apple documents no
// per-core residency limit, so this is an observed bound.
#define IREE_HAL_METAL_MAX_RESIDENT_THREADS_PER_CORE 3072u

// Device facts executables need to size per-export resources.
typedef struct iree_hal_metal_executable_device_t {
  id<MTLDevice> device;
  // Keeps workgroup storage pools resident; retained by executables with a
  // pool.
  iree_hal_slab_provider_t* slab_provider;
  // Upper bound on work-items simultaneously resident on the device: its GPU
  // core count times IREE_HAL_METAL_MAX_RESIDENT_THREADS_PER_CORE. Sizes
  // workgroup storage pools so that every resident workgroup finds a slot.
  uint32_t resident_thread_capacity;
} iree_hal_metal_executable_device_t;

// Compiles the MSL source in |params| and creates one pipeline per export.
iree_status_t iree_hal_metal_executable_create(
    const iree_hal_metal_executable_device_t* device,
    const iree_hal_queue_family_t* queue_family,
    const iree_hal_executable_load_params_t* params,
    iree_allocator_t host_allocator, iree_hal_executable_t** out_executable);

// Returns true if |executable| is a Metal executable.
bool iree_hal_metal_executable_isa(iree_hal_executable_t* executable);

// Returns the pipeline for |function| or an error if out of range.
iree_status_t iree_hal_metal_executable_lookup_pipeline(
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    const iree_hal_metal_pipeline_t** out_pipeline);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_METAL_EXECUTABLE_H_
