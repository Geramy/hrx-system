// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_METAL_FRAGMENT_LEGALIZATION_H_
#define LOOM_TARGET_ARCH_METAL_FRAGMENT_LEGALIZATION_H_

#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Rewrites 16x16 wave32 vector.fragment.load and vector.fragment.store into
// per-lane memory operations at the coordinates of Metal's wave32 fragment
// layout (lower/matrix.c): lane L holds lhs row L%16 and rhs column L%16 over
// K, and result element e at row 2*e + L/16, column L%16. Loaded payloads are
// rewrapped in vector.fragment so vector.mma keeps its fragment facts.
// A vector.fragment whose remaining users are lane extracts forwards its data.
// Both rewrites run only in FINAL legalization; earlier expansion would let
// vector-bank scalar replacement split accumulators away from their facts.
iree_status_t loom_metal_legalize_wave32_fragment_memory(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

// Realizes a 16x16x16 wave32 vector.mma (loom_metal_matrix_is_wave32_mma) as
// eight native 8x8x8 simdgroup_matrix steps. SIMD-group shuffles move the
// operands into the native fragment layout and the result back, so the op
// keeps its wave32 payload contract. Runs in FINAL legalization.
iree_status_t loom_metal_legalize_wave32_mma(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_FRAGMENT_LEGALIZATION_H_
