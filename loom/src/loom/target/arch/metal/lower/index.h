// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Metal index carriers.
//
// A Metal index is 32 bits wide unless its value needs more. Values whose facts
// exceed the signed 32-bit domain, and values whose unresolved envelope derives
// from such producers, travel in a 64-bit metal.value register spelled i64. The
// shared representation plan selects one carrier per value; AIR descriptors are
// type-polymorphic, so only operand conversions and receiving carriers differ
// between the two forms.

#ifndef LOOM_TARGET_ARCH_METAL_LOWER_INDEX_H_
#define LOOM_TARGET_ARCH_METAL_LOWER_INDEX_H_

#include "loom/codegen/low/lower/lower.h"
#include "loom/codegen/low/lower/representation_observer.h"

#ifdef __cplusplus
extern "C" {
#endif

// Index carrier representations selected by the shared representation plan.
// The contract generator (py/loom/target/arch/metal/contracts.py) guards rule
// variants with these IDs.
enum {
  // reg<metal.value : index>, an AIR i32.
  LOOM_METAL_INDEX_REPRESENTATION_NATIVE = 1,
  // reg<metal.value : i64>.
  LOOM_METAL_INDEX_REPRESENTATION_WIDE = 2,
};

// Index carrier observation composed into the Metal source representation
// provider (source_representation.c). Callbacks record only index values.

typedef enum loom_metal_index_boundary_action_e {
  // Results are index producers with no carrier inherited from operands.
  LOOM_METAL_INDEX_BOUNDARY_RESULT = 0,
  // An unproven result inherits the carrier of every unproven index operand.
  LOOM_METAL_INDEX_BOUNDARY_ARITHMETIC = 1,
  // As ARITHMETIC, but only the shifted operand; counts never set the width.
  LOOM_METAL_INDEX_BOUNDARY_SHIFT = 2,
  // index.cast: a fixed-width input outside the native domain is wide.
  LOOM_METAL_INDEX_BOUNDARY_CAST = 3,
  // scf.for: the induction variable covers every bound.
  LOOM_METAL_INDEX_BOUNDARY_LOOP = 4,
} loom_metal_index_boundary_action_t;

// Returns true when |relation| joins two index values into one carrier.
bool loom_metal_index_representation_relation(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, const loom_value_relation_t* relation,
    loom_low_lower_representation_recorder_t* recorder);

// Observes the index results of one boundary row.
void loom_metal_index_representation_observe_boundary(
    loom_metal_index_boundary_action_t action, loom_low_lower_context_t* context,
    const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder);

// Observes the index operands and results of a callable boundary.
void loom_metal_index_representation_observe_callable_boundary(
    void* user_data,
    loom_low_lower_representation_callable_boundary_kind_t kind,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder);

// Observes an index operand no boundary or relation claimed.
void loom_metal_index_representation_observe_unclaimed_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, uint16_t source_operand_index,
    loom_low_lower_representation_recorder_t* recorder);

// Maps an index source value to its selected carrier register type.
iree_status_t loom_metal_map_index_value(loom_low_lower_context_t* context,
                                         loom_value_id_t source_value_id,
                                         loom_type_t* out_type);

// Joins index carriers at structural and callable boundaries: the wide carrier
// accepts either input without loss. Other types have no common carrier.
loom_type_t loom_metal_join_carrier_type(loom_type_t source_type,
                                         loom_type_t lhs, loom_type_t rhs);

// Admits an index call operand or result whose carrier differs from its
// receiver when widening, or when narrowing keeps every possible value.
bool loom_metal_control_operand_accepts(const loom_fact_context_t* fact_context,
                                        loom_type_t source_type,
                                        loom_value_facts_t source_facts,
                                        loom_type_t actual_type,
                                        loom_type_t required_type);

// Retains the extension or truncation between two index carriers.
iree_status_t loom_metal_index_prepare_control_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_value_id_t source_value_id,
    loom_type_t actual_type, loom_type_t required_type, const void** out_plan);

// Emits a retained carrier conversion into |required_type|.
iree_status_t loom_metal_index_emit_control_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_value_id_t source_value_id,
    loom_value_id_t low_value_id, loom_type_t required_type, const void* plan,
    loom_value_id_t* out_low_value_id);

// Value materializers for index operands of generated contract rules.
//
// Native computation is exact when every index operand and result either fits
// the signed 32-bit domain or keeps the native carrier; otherwise the operation
// computes in the wide carrier. Operands are converted to the computing carrier
// at each use without changing the producer's selected carrier.

// Every index carrier can supply native coordinate bits.
iree_status_t loom_metal_can_materialize_native_index(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t source_value_id, bool* out_can_materialize);

// Matches operations that must compute in the wide carrier.
iree_status_t loom_metal_can_materialize_wide_index(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t source_value_id, bool* out_can_materialize);

// Retains the conversion of an operand to the native carrier, if any.
iree_status_t loom_metal_prepare_native_index(loom_low_lower_context_t* context,
                                              loom_value_id_t source_value_id,
                                              const void** out_plan);

// Retains the conversion of an operand to the wide carrier, if any.
iree_status_t loom_metal_prepare_wide_index(loom_low_lower_context_t* context,
                                            loom_value_id_t source_value_id,
                                            const void** out_plan);

// Returns the carrier produced by a prepared operand conversion.
loom_type_t loom_metal_materialized_index_type(
    const loom_low_lower_context_t* context, loom_value_id_t source_value_id,
    const void* plan);

// Emits a prepared operand conversion, or returns the producer's carrier.
iree_status_t loom_metal_emit_index_operand(loom_low_lower_context_t* context,
                                            const loom_op_t* source_op,
                                            loom_value_id_t source_value_id,
                                            const void* plan,
                                            loom_value_id_t* out_low_value_id);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_LOWER_INDEX_H_
