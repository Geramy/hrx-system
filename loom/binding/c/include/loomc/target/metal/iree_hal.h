// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOMC_TARGET_METAL_IREE_HAL_H_
#define LOOMC_TARGET_METAL_IREE_HAL_H_

#include "loomc/target/iree_hal.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Returns the IREE HAL target provider for Apple GPUs using native Metal
/// libraries.
///
/// The provider claims devices whose immutable device facts advertise the
/// `metal:air2.8+bda` executable target. Kernels compile through the native
/// Metal Low representation and are emitted as AIR bitcode in a metallib
/// container that the driver loads without a source compiler. Without a caller
/// profile the provider selects the named `metal:apple9` profile. A caller
/// profile must produce the metallib artifact format.
///
/// @return Process-lifetime provider descriptor.
LOOMC_API_EXPORT const loomc_iree_hal_target_provider_t*
loomc_metal_metallib_iree_hal_target_provider(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOMC_TARGET_METAL_IREE_HAL_H_
