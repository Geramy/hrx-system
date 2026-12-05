// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compiler-owned physical-representation policy for accumulator-like matrix
// fragments.
//
// A vector.mma accumulator is a lane-distributed value whose element-to-
// coordinate map is a property of the selected matrix realization, not of its
// source type. The common policy below decides which source operations keep a
// fragment in one realization (structural transport, accumulator-compatible
// elementwise and select payloads, fragment aliases), which observe its lanes
// in the source-visible coordinate map (lane extracts, lane-varying selects,
// callables, unclaimed vector uses), and where lane-built payloads enter a
// fragment component. Targets describe only their legal realizations and
// costs through loom_low_lower_matrix_fragment_representation_target_t. The
// policy runs inside the compiler-owned representation observer and records
// into the shared representation plan; it never walks source IR.
//
// Targets compose the policy into their
// loom_low_lower_representation_provider_t: relation, boundary, callable and
// unclaimed-operand callbacks forward to the functions below, and boundary rows
// use the shared action ids.

#ifndef LOOM_CODEGEN_LOW_LOWER_MATRIX_FRAGMENT_REPRESENTATION_H_
#define LOOM_CODEGEN_LOW_LOWER_MATRIX_FRAGMENT_REPRESENTATION_H_

#include "loom/codegen/low/lower/representation_observer.h"
#include "loom/ops/vector/fragment.h"

#ifdef __cplusplus
extern "C" {
#endif

// Boundary actions owned by the shared policy. Targets reserve action ids at
// or above LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_COUNT_ for their own rows.
typedef enum loom_low_lower_matrix_fragment_action_e {
  // Every accumulator-like operand and/or result selected by the boundary
  // flags is observed in the source-visible coordinate map.
  LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE = 0,
  // vector.fragment.load/store payload.
  LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_MEMORY = 1,
  // vector.mma result and init.
  LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_MMA = 2,
  // vector.fragment payload alias.
  LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_FRAGMENT = 3,
  // scf.select/vector.select with condition/payload/payload operands.
  LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_SELECT = 4,
  LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_COUNT_ = 5,
} loom_low_lower_matrix_fragment_action_t;

enum loom_low_lower_matrix_fragment_capability_bits_e {
  LOOM_LOW_LOWER_MATRIX_FRAGMENT_CAPABILITY_NONE = 0,
  // constrain_observable records the observable realizations of a payload
  // from its type alone, for a value whose fragment facts were lost (an empty
  // |fragment|). Fragment facts do not survive control-flow meets with
  // fact-free seeds, so only then do fact-free values join fragment
  // components: a value whose producer honors the plan (see
  // loom_low_lower_matrix_fragment_has_aware_producer) shares its operands'
  // realization, and any other lane-dependent value is pinned observable
  // wherever it is related or used. Without the capability a fact-free value
  // joins a fragment component only through control-flow transport or a
  // component its accumulator relations already constrained.
  LOOM_LOW_LOWER_MATRIX_FRAGMENT_CAPABILITY_FACT_FREE_PAYLOADS = 1u << 0,
};
typedef uint8_t loom_low_lower_matrix_fragment_capabilities_t;

// Target description of its accumulator fragment realizations. Callbacks are
// infallible except through the recorder and must not walk source IR.
typedef struct loom_low_lower_matrix_fragment_representation_target_t {
  // Records the realizations in which |value_id| presents the source-visible
  // coordinate map required by a lane observation. |fragment| is the value's
  // accumulator-like fragment fact, or empty for a fact-free payload when the
  // target declares LOOM_LOW_LOWER_MATRIX_FRAGMENT_CAPABILITY_FACT_FREE_PAYLOADS
  // (record nothing for a type no realization carries).
  void (*constrain_observable)(
      loom_low_lower_context_t* context, loom_value_id_t value_id,
      loom_vector_fragment_fact_t fragment,
      loom_low_lower_representation_recorder_t* recorder);
  // Records the realizations available for a vector.mma result, including
  // their costs, and any equality it requires with the init operand. A target
  // whose matrix instruction ties init and result records their union; one
  // that converts a differently realized init during lowering does not.
  void (*observe_mma)(loom_low_lower_context_t* context,
                      const loom_op_t* source_op,
                      loom_low_lower_representation_recorder_t* recorder);
  // Writes the exact realizations of the accumulator-like payload of a
  // vector.fragment.load or result vector.fragment.store into |candidates|
  // (capacity |candidate_capacity|). Zero candidates select the observable
  // realizations.
  iree_status_t (*memory_realizations)(
      loom_low_lower_context_t* context, const loom_op_t* source_op,
      loom_low_representation_candidate_t* candidates,
      iree_host_size_t candidate_capacity, iree_host_size_t* out_count);
  // Declared policy capabilities
  // (loom_low_lower_matrix_fragment_capability_bits_e).
  loom_low_lower_matrix_fragment_capabilities_t capabilities;
} loom_low_lower_matrix_fragment_representation_target_t;

// Upper bound on candidates written by memory_realizations.
#define LOOM_LOW_LOWER_MATRIX_FRAGMENT_MEMORY_CANDIDATE_CAPACITY 64

// Returns the accumulator-like fragment fact of |value_id|.
bool loom_low_lower_matrix_fragment_accumulator_fact(
    loom_low_lower_context_t* context, loom_value_id_t value_id,
    loom_vector_fragment_fact_t* out_fragment);

// Returns whether |value_id| has the same value in every lane coordinate, so
// exchanging coordinates (any realization change) preserves it: a uniform
// scalar, a uniform-element vector, or a vector whose equal elements have one
// exact bit pattern.
bool loom_low_lower_matrix_fragment_is_coordinate_invariant(
    loom_low_lower_context_t* context, loom_value_id_t value_id);

// Returns whether every lane holds the same |value_id|, looking through a
// vector.fragment wrapper without parameters to its data. Its elements may
// differ; a fragment of it has equal rows in every half-wave, so a layout
// change moves values only within each lane.
bool loom_low_lower_matrix_fragment_is_lane_uniform(
    loom_low_lower_context_t* context, loom_value_id_t value_id);

// Returns whether |op| executes with every SIMD-group lane together, so a
// cross-lane realization placed beside it reads only active lanes.
bool loom_low_lower_matrix_fragment_executes_uniformly(
    loom_low_lower_context_t* context, const loom_op_t* op);

// Returns the factor scaling a per-execution cost of |op|: 16 per enclosing
// natural loop, at most three, so a component prefers converting once outside
// a loop to converting every iteration.
uint32_t loom_low_lower_matrix_fragment_execution_weight(
    loom_low_lower_context_t* context, const loom_op_t* op);

// Returns whether |kind| is a lanewise float vector operation, vector.addf
// through vector.fmaf, whose result shares its operands' layout.
bool loom_low_lower_matrix_fragment_is_lanewise_float(loom_op_kind_t kind);

// Returns whether |value_id| is produced where lowering honors its planned
// realization: a control-flow carrier other than a function argument, a
// region result, a vector.mma or vector.fragment, a select, or a lanewise
// float operation,
// whose own inputs are related in turn. A function argument and any other
// producer present the source-visible coordinate map.
bool loom_low_lower_matrix_fragment_has_aware_producer(
    loom_low_lower_context_t* context, loom_value_id_t value_id);

// Returns whether a vector relation changes only the numeric carrier: an
// elementwise relation between vectors with equal static element counts.
bool loom_low_lower_matrix_fragment_has_numeric_carrier_relation(
    loom_low_lower_context_t* context, const loom_value_relation_t* relation);

// Pins |value_id| to the observable realizations when it is accumulator-like,
// or when it is a lane-dependent fact-free vector and the target declares
// LOOM_LOW_LOWER_MATRIX_FRAGMENT_CAPABILITY_FACT_FREE_PAYLOADS.
void loom_low_lower_matrix_fragment_pin_value(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_context_t* context, loom_value_id_t value_id,
    loom_low_lower_representation_recorder_t* recorder);
void loom_low_lower_matrix_fragment_pin_values(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_context_t* context, const loom_value_id_t* value_ids,
    iree_host_size_t value_count,
    loom_low_lower_representation_recorder_t* recorder);

// Returns false when |relation| on |source_op| can never be a representation
// equality for matrix fragments: the vector.mma init/result tie (owned by the
// MMA boundary) and type-changing relations. Otherwise reports whether the
// related values have equal types.
bool loom_low_lower_matrix_fragment_relation_admits(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_value_relation_t* relation, bool* out_equal_types);

// Shared fragment relation policy for a relation admitted above whose values
// have equal types or a numeric-carrier relation. Returns true when both
// values must share one realization; may constrain the destination to the
// observable realizations when a lane-varying payload enters it.
bool loom_low_lower_matrix_fragment_relation(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_context_t* context, const loom_value_relation_t* relation,
    bool equal_types, loom_low_lower_representation_recorder_t* recorder);

// Relates a vector.fragment result to its payload when the payload already
// carries a fragment realization: an accumulator payload with a matching
// contract, a coordinate-invariant payload, or a fact-free payload that the
// alias joins (see LOOM_LOW_LOWER_MATRIX_FRAGMENT_CAPABILITY_FACT_FREE_PAYLOADS).
// Returns false for a lane-built payload in the source-visible coordinate
// map, which the caller pins or converts.
bool loom_low_lower_matrix_fragment_observe_alias(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder);

// Observes one shared boundary action
// (loom_low_lower_matrix_fragment_action_t).
void loom_low_lower_matrix_fragment_observe_boundary(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    uint8_t action, loom_low_lower_representation_boundary_flags_t flags,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder);

// Pins fragment values crossing a callable boundary.
void loom_low_lower_matrix_fragment_observe_callable_boundary(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_representation_callable_boundary_kind_t kind,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder);

// Pins an unclaimed vector operand use.
void loom_low_lower_matrix_fragment_observe_unclaimed_operand(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    uint16_t source_operand_index,
    loom_low_lower_representation_recorder_t* recorder);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_LOWER_MATRIX_FRAGMENT_REPRESENTATION_H_
