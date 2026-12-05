// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Physical realizations of 16x16x16 wave32 matrix fragments on Apple
// simdgroup_matrix.
//
// A wave32 accumulator (lower/matrix.c) is realized either in its source-
// visible coordinate map (WAVE32: lane L holds column L%16 at rows 2*e + L/16)
// or as four native 8x8 parity tiles (NATIVE_8X8: tile (p, j) holds rows
// 2*i + p of columns 8*j..8*j+7 at elements 4*p + 2*j and 4*p + 2*j + 1, and
// in each tile lane l holds row ((l>>1)&3) + 4*(l>>4) at columns c0 and
// c0 + 1 with c0 = 2*(l&1) + 4*((l>>3)&1)). Half-wave p computes rows of
// parity p from its own lhs and rhs, so the halves need not hold equal
// operands. The layout table in matrix_fragment.c defines every conversion.
// The shared matrix fragment representation policy selects one realization
// per accumulator component; vector.mma prefers NATIVE_8X8 and every lane
// observation other than a vector.extract every lane executes selects WAVE32.
//
// Lowering executes a wave32 vector.mma as eight native 8x8x8 steps.
// Operands that are not already native are converted with SIMD-group shuffles
// through shared realizations placed after the converted value's definition,
// so a loop-invariant operand converts once outside its loop and every user of
// one value shares one conversion. Lane extracts of a NATIVE_8X8 accumulator
// read one shared conversion to WAVE32.

#ifndef LOOM_TARGET_ARCH_METAL_LOWER_MATRIX_FRAGMENT_H_
#define LOOM_TARGET_ARCH_METAL_LOWER_MATRIX_FRAGMENT_H_

#include "loom/codegen/low/lower/lower.h"
#include "loom/codegen/low/lower/matrix_fragment_representation.h"
#include "loom/codegen/low/lower/representation_observer.h"

#ifdef __cplusplus
extern "C" {
#endif

// Physical realizations of a wave32 accumulator fragment. The IDs share the
// Metal source representation plan with the index carriers (index.h).
typedef enum loom_metal_matrix_representation_e {
  // Source-visible wave32 coordinate map.
  LOOM_METAL_MATRIX_REPRESENTATION_WAVE32 = 3,
  // Four native simdgroup_matrix 8x8 tiles.
  LOOM_METAL_MATRIX_REPRESENTATION_NATIVE_8X8 = 4,
} loom_metal_matrix_representation_t;

// Metal accumulator boundary actions, numbered after the shared
// loom_low_lower_matrix_fragment_action_t values.
typedef enum loom_metal_matrix_action_e {
  // vector.fragment: the shared alias rule, then the conversion of a
  // lane-built payload into a native component.
  LOOM_METAL_MATRIX_ACTION_FRAGMENT =
      LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_COUNT_,
  // vector.extract: a lane extract every lane executes converts at the
  // consumer instead of constraining the accumulator.
  LOOM_METAL_MATRIX_ACTION_EXTRACT,
  LOOM_METAL_MATRIX_ACTION_COUNT_,
} loom_metal_matrix_action_t;

// Accumulator fragment observation composed into the Metal source
// representation provider (source_representation.c). Boundary actions are the
// shared loom_low_lower_matrix_fragment_action_t values and
// loom_metal_matrix_action_t.
bool loom_metal_matrix_representation_relation(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, const loom_value_relation_t* relation,
    loom_low_lower_representation_recorder_t* recorder);
void loom_metal_matrix_representation_observe_boundary(
    void* user_data, uint8_t action,
    loom_low_lower_representation_boundary_flags_t flags,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder);
void loom_metal_matrix_representation_observe_callable_boundary(
    void* user_data,
    loom_low_lower_representation_callable_boundary_kind_t kind,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder);
void loom_metal_matrix_representation_observe_unclaimed_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, uint16_t source_operand_index,
    loom_low_lower_representation_recorder_t* recorder);

// Selects target plans for wave32 vector.mma and for lane extracts of a
// NATIVE_8X8 accumulator. Leaves |out_plan| empty for every other op.
iree_status_t loom_metal_matrix_fragment_select_op(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t* out_plan);

// True when |plan| was selected by loom_metal_matrix_fragment_select_op.
bool loom_metal_matrix_fragment_plan_isa(loom_low_lower_plan_t plan);

// Requests the shared operand conversions of a selected plan.
iree_status_t loom_metal_matrix_fragment_finalize_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t plan);

// Emits a selected plan.
iree_status_t loom_metal_matrix_fragment_emit_op(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_LOWER_MATRIX_FRAGMENT_H_
