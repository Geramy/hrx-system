// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_METAL_LOWER_GLOBAL_H_
#define LOOM_TARGET_ARCH_METAL_LOWER_GLOBAL_H_

#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

// Plans global.load of a read-only data symbol; other ops get an empty plan.
iree_status_t loom_metal_select_op(void* user_data,
                                   loom_low_lower_context_t* context,
                                   const loom_op_t* source_op,
                                   loom_low_lower_plan_t* out_plan);

// Emits metal.global_address for a planned read-only data symbol load.
iree_status_t loom_metal_emit_op(void* user_data,
                                 loom_low_lower_context_t* context,
                                 const loom_op_t* source_op,
                                 loom_low_lower_plan_t plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_LOWER_GLOBAL_H_
