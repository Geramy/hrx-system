// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Metal target-family records.

#ifndef LOOM_TARGET_ARCH_METAL_RECORDS_TARGET_RECORDS_H_
#define LOOM_TARGET_ARCH_METAL_RECORDS_TARGET_RECORDS_H_

#include "loom/target/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Stable identity of the metal.air.core descriptor set, contract set and
// schedule model (stable_id_from_string("metal.air.core")).
#define LOOM_METAL_AIR_CORE_STABLE_ID UINT64_C(0x5bd7f35177595063)

// AIR address spaces used by Metal kernels.
enum {
  LOOM_METAL_ADDRESS_SPACE_THREAD = 0,
  LOOM_METAL_ADDRESS_SPACE_DEVICE = 1,
  LOOM_METAL_ADDRESS_SPACE_CONSTANT = 2,
  LOOM_METAL_ADDRESS_SPACE_THREADGROUP = 3,
};

extern const loom_target_bundle_t loom_metal_low_target_bundle_apple9;

extern const loom_target_bundle_table_t loom_metal_target_bundles;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_RECORDS_TARGET_RECORDS_H_
