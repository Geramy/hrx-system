// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_METAL_API_H_
#define IREE_HAL_DRIVER_METAL_API_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

//===----------------------------------------------------------------------===//
// iree_hal_metal_driver_t
//===----------------------------------------------------------------------===//

// Parameters for configuring an iree_hal_metal_driver_t.
// Must be initialized with iree_hal_metal_driver_options_initialize prior to
// use.
typedef struct iree_hal_metal_driver_options_t {
  int reserved;
} iree_hal_metal_driver_options_t;

// Initializes the given |out_options| with default driver creation options.
IREE_API_EXPORT void iree_hal_metal_driver_options_initialize(
    iree_hal_metal_driver_options_t* out_options);

// Creates a Metal HAL driver from which devices can be enumerated and created.
//
// Devices are enumerated with MTLCopyAllDevices. A device path is either the
// hexadecimal MTLDevice.registryID or a decimal enumeration index; the default
// device is MTLCreateSystemDefaultDevice.
//
// |out_driver| must be released by the caller (see iree_hal_driver_release).
IREE_API_EXPORT iree_status_t iree_hal_metal_driver_create(
    iree_string_view_t identifier,
    const iree_hal_metal_driver_options_t* options,
    iree_allocator_t host_allocator, iree_hal_driver_t** out_driver);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_METAL_API_H_
