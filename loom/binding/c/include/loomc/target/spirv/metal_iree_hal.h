// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOMC_TARGET_SPIRV_METAL_IREE_HAL_H_
#define LOOMC_TARGET_SPIRV_METAL_IREE_HAL_H_

#include "loomc/target/iree_hal.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Returns the IREE HAL target provider for Apple Metal devices.
///
/// The provider claims devices whose immutable device facts advertise the
/// `metal:msl3.2+bda` executable target. Kernels compile through the logical
/// SPIR-V Low representation and are emitted as Metal Shading Language source
/// using the raw buffer-device-address dispatch ABI. Without a caller profile
/// the provider selects the named `spirv:msl3.2+bda` profile. A caller profile
/// must be a SPIR-V profile whose artifact format is Metal source.
///
/// @return Process-lifetime provider descriptor.
LOOMC_API_EXPORT const loomc_iree_hal_target_provider_t*
loomc_metal_iree_hal_target_provider(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOMC_TARGET_SPIRV_METAL_IREE_HAL_H_
