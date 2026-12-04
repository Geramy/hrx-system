// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Metal source-to-low lowering policy.
//
// This package-local policy plugs the generic source-to-low lowerer into the
// metal.air.core descriptor set. AIR is SSA LLVM IR: every scalar and native
// vector value lives in one virtual metal.value register whose Low type keeps
// the source element type, and device/threadgroup memory roots live in
// pointer registers.

#ifndef LOOM_TARGET_ARCH_METAL_LOWER_LOWER_H_
#define LOOM_TARGET_ARCH_METAL_LOWER_LOWER_H_

#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns whether |source_type| is a scalar or native (1-4 lane) static vector
// that one metal.value register carries.
bool loom_metal_source_type_is_value(loom_type_t source_type);

// Returns the package-local lowering policy for the Metal AIR descriptor set.
const loom_low_lower_policy_t* loom_metal_low_lower_policy(void);

// Initializes a target-owned registry mapping Metal target-contract keys to
// their source-to-low lowering policies.
void loom_metal_low_lower_policy_registry_initialize(
    loom_low_lower_policy_registry_t* out_registry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_LOWER_LOWER_H_
