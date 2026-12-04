// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_METAL_DEVICE_H_
#define IREE_HAL_DRIVER_METAL_DEVICE_H_

#import <Metal/Metal.h>

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Creates a HAL device on |device| with one queue family of one queue.
//
// All allocations are MTLStorageModeShared buffers kept in one per-device
// MTLResidencySet attached to every command queue, so executables reach them
// through MTLBuffer.gpuAddress without argument binding.
iree_status_t iree_hal_metal_device_create(
    iree_string_view_t identifier, id<MTLDevice> device,
    const iree_hal_device_create_params_t* create_params,
    iree_allocator_t host_allocator, iree_hal_device_t** out_device);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_METAL_DEVICE_H_
