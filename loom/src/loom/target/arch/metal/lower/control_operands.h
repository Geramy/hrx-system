// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_METAL_LOWER_CONTROL_OPERANDS_H_
#define LOOM_TARGET_ARCH_METAL_LOWER_CONTROL_OPERANDS_H_

#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

// Prepares a branch or structured-control operand whose carrier differs from
// its receiver. Index values convert between their native and wide carriers. A
// null buffer is rematerialized as the receiving address space's null pointer;
// pointers of distinct address spaces are otherwise not convertible and are
// rejected.
iree_status_t loom_metal_prepare_control_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_terminator, loom_value_id_t source_value,
    loom_type_t actual_type, loom_type_t required_type, const void** out_plan);

// Emits a conversion prepared by loom_metal_prepare_control_operand.
iree_status_t loom_metal_emit_control_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_terminator, loom_value_id_t source_value_id,
    loom_value_id_t low_value_id, loom_type_t required_low_type,
    const void* plan, loom_value_id_t* out_low_value_id);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_LOWER_CONTROL_OPERANDS_H_
