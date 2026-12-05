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
/// profile the provider selects the profile of the newest Apple GPU family the
/// device advertises as an exact target (`metal:air2.8+bda+apple10` selects
/// `metal:apple10`, `metal:air2.8+bda+apple9` selects `metal:apple9`), and
/// `metal:apple9` when it advertises none. A caller profile must produce the
/// metallib artifact format, and a family profile must not be newer than the
/// device's family.
///
/// @return Process-lifetime provider descriptor.
LOOMC_API_EXPORT const loomc_iree_hal_target_provider_t*
loomc_metal_metallib_iree_hal_target_provider(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOMC_TARGET_METAL_IREE_HAL_H_
