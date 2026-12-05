// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_METAL_LOWER_MATRIX_H_
#define LOOM_TARGET_ARCH_METAL_LOWER_MATRIX_H_

#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

// Shared source-to-matrix options for Apple simdgroup_matrix contractions:
// subgroup-lane fragments over 32-wide SIMD-groups.
iree_status_t loom_metal_descriptor_matrix_options(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    loom_contract_vector_mma_options_t* out_options);

// Selects metal.simdgroup_matrix_mma for 8x8x8 contractions with f16, bf16 or
// f32 operands whose lanes each carry two elements of every fragment, and for
// wave32 16x16x16 f16 or bf16 x f32 contractions that lowering executes as
// eight native steps.
iree_status_t loom_metal_descriptor_matrix_query(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    const loom_op_t* source_op, const loom_contract_request_t* contract_request,
    loom_target_contract_query_result_t* out_result);

// True when |value_id| has the wave32 accumulator payload type vector<8xf32>.
bool loom_metal_matrix_is_wave32_accumulator(const loom_module_t* module,
                                             loom_value_id_t value_id);

// True when |op| is a 16x16x16 f16 x f16 + f32 vector.mma in the wave32
// fragment layout (lane L holds lhs row L%16 and rhs column L%16 over K, and
// result element e at row 2*e + L/16, column L%16). Lowering realizes these
// with eight native 8x8x8 simdgroup_matrix steps (matrix_fragment.c).
bool loom_metal_matrix_is_wave32_mma(const loom_module_t* module,
                                     const loom_value_fact_table_t* fact_table,
                                     const loom_op_t* op);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_LOWER_MATRIX_H_
