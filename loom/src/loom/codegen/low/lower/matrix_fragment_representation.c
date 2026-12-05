// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/lower/matrix_fragment_representation.h"

#include "loom/ir/float_facts.h"
#include "loom/ir/module.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/util/fact_extensions.h"
#include "loom/util/fact_origin.h"
#include "loom/util/fact_table.h"

IREE_ATTRIBUTE_NOINLINE bool loom_low_lower_matrix_fragment_accumulator_fact(
    loom_low_lower_context_t* context, loom_value_id_t value_id,
    loom_vector_fragment_fact_t* out_fragment) {
  loom_vector_fragment_fact_initialize(out_fragment);
  const loom_value_fact_table_t* fact_table =
      loom_low_lower_context_fact_table(context);
  return fact_table != NULL &&
         loom_vector_fragment_fact_query_value_facts(
             &fact_table->context,
             loom_value_fact_table_lookup(fact_table, value_id),
             out_fragment) &&
         loom_vector_fragment_fact_is_accumulator_like(*out_fragment);
}

bool loom_low_lower_matrix_fragment_is_coordinate_invariant(
    loom_low_lower_context_t* context, loom_value_id_t value_id) {
  const loom_value_fact_table_t* fact_table =
      loom_low_lower_context_fact_table(context);
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_type_t type = loom_module_value_type(module, value_id);
  const loom_value_facts_t facts =
      loom_value_fact_table_lookup(fact_table, value_id);
  if (loom_type_is_scalar(type)) {
    return loom_value_facts_is_subgroup_uniform(facts);
  }
  loom_value_id_t scalar = LOOM_VALUE_ID_INVALID;
  if (loom_value_fact_table_query_uniform_element_origin(fact_table, module,
                                                         value_id, &scalar) &&
      loom_value_facts_is_subgroup_uniform(
          loom_value_fact_table_lookup(fact_table, scalar))) {
    return true;
  }
  // Equal abstract element facts alone do not prove equal values. A constant
  // bit pattern does; a lane-dependent splat does not survive operand exchange.
  loom_value_facts_t element_facts = loom_value_facts_unknown();
  uint64_t bits = 0;
  const loom_scalar_type_t element_type = loom_type_element_type(type);
  return loom_value_facts_query_all_equal_element(&fact_table->context, facts,
                                                  &element_facts) &&
         (loom_value_facts_as_exact_raw_bits(
              element_facts, loom_scalar_type_bitwidth(element_type), &bits) ||
          loom_value_facts_as_exact_float_bits(element_type, element_facts,
                                               &bits));
}

bool loom_low_lower_matrix_fragment_is_lane_uniform(
    loom_low_lower_context_t* context, loom_value_id_t value_id) {
  const loom_value_fact_table_t* fact_table =
      loom_low_lower_context_fact_table(context);
  if (fact_table == NULL) {
    return false;
  }
  if (loom_value_facts_is_subgroup_uniform(
          loom_value_fact_table_lookup(fact_table, value_id))) {
    return true;
  }
  const loom_value_t* value =
      loom_module_value(loom_low_lower_context_module(context), value_id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* definition = loom_value_def_op(value);
  return definition && loom_vector_fragment_isa(definition) &&
         loom_vector_fragment_params(definition).count == 0 &&
         loom_value_facts_is_subgroup_uniform(loom_value_fact_table_lookup(
             fact_table, loom_vector_fragment_data(definition)));
}

bool loom_low_lower_matrix_fragment_executes_uniformly(
    loom_low_lower_context_t* context, const loom_op_t* op) {
  const loom_value_fact_cfg_region_t* cfg = loom_low_lower_context_cfg(context);
  if (cfg == NULL) {
    return op->parent_block->parent_region ==
           loom_op_regions(loom_low_lower_context_source_function(context).op)[0];
  }
  const loom_block_t* block = op->parent_block;
  return block->parent_region == cfg->graph.region &&
         loom_value_facts_is_subgroup_uniform(loom_value_fact_control_execution(
             cfg->control, block->region_index));
}

uint32_t loom_low_lower_matrix_fragment_execution_weight(
    loom_low_lower_context_t* context, const loom_op_t* op) {
  const loom_value_fact_cfg_region_t* cfg = loom_low_lower_context_cfg(context);
  if (cfg == NULL || op->parent_block->parent_region != cfg->graph.region) {
    return 1;
  }
  const uint16_t loop = loom_cfg_loop_nest_innermost(
      &cfg->loops, op->parent_block->region_index);
  if (loop == LOOM_CFG_LOOP_NEST_NONE) {
    return 1;
  }
  const uint16_t depth = cfg->loops.loops[loop].depth;
  return 1u << (4u * (depth < 3 ? depth : 3));
}

bool loom_low_lower_matrix_fragment_is_lanewise_float(loom_op_kind_t kind) {
  static_assert((loom_op_kind_t)LOOM_OP_VECTOR_ADDF <
                    (loom_op_kind_t)LOOM_OP_VECTOR_SUBF &&
                    (loom_op_kind_t)LOOM_OP_VECTOR_SUBF <
                        (loom_op_kind_t)LOOM_OP_VECTOR_MULF &&
                    (loom_op_kind_t)LOOM_OP_VECTOR_MULF <
                        (loom_op_kind_t)LOOM_OP_VECTOR_FMAF,
                "lanewise float vector operations must stay contiguous");
  return kind >= (loom_op_kind_t)LOOM_OP_VECTOR_ADDF &&
         kind <= (loom_op_kind_t)LOOM_OP_VECTOR_FMAF;
}

bool loom_low_lower_matrix_fragment_has_aware_producer(
    loom_low_lower_context_t* context, loom_value_id_t value_id) {
  const loom_value_t* value =
      loom_module_value(loom_low_lower_context_module(context), value_id);
  if (loom_value_is_block_arg(value)) {
    const loom_block_t* block = loom_value_def_block(value);
    return block->region_index != 0 ||
           block->parent_region !=
               loom_op_regions(
                   loom_low_lower_context_source_function(context).op)[0];
  }
  const loom_op_t* definition = loom_value_def_op(value);
  if (definition == NULL) {
    return false;
  }
  // Region results transport what their regions yield.
  if (definition->region_count != 0) {
    return true;
  }
  const loom_op_kind_t kind = (loom_op_kind_t)definition->kind;
  return kind == LOOM_OP_VECTOR_MMA || kind == LOOM_OP_VECTOR_FRAGMENT ||
         kind == LOOM_OP_VECTOR_SELECT || kind == LOOM_OP_SCF_SELECT ||
         loom_low_lower_matrix_fragment_is_lanewise_float(kind);
}

// Returns whether the target observes fact-free payloads and |value_id| is a
// lane-dependent vector without accumulator facts.
static bool loom_low_lower_matrix_fragment_is_fact_free_payload(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_context_t* context, loom_value_id_t value_id) {
  loom_vector_fragment_fact_t fragment;
  return iree_any_bit_set(
             target->capabilities,
             LOOM_LOW_LOWER_MATRIX_FRAGMENT_CAPABILITY_FACT_FREE_PAYLOADS) &&
         loom_type_is_vector(loom_module_value_type(
             loom_low_lower_context_module(context), value_id)) &&
         !loom_low_lower_matrix_fragment_accumulator_fact(context, value_id,
                                                          &fragment) &&
         !loom_low_lower_matrix_fragment_is_coordinate_invariant(context,
                                                                 value_id);
}

// Pins a fact-free payload to the observable realizations of its type.
static void loom_low_lower_matrix_fragment_pin_fact_free(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_context_t* context, loom_value_id_t value_id,
    loom_low_lower_representation_recorder_t* recorder) {
  loom_vector_fragment_fact_t empty;
  loom_vector_fragment_fact_initialize(&empty);
  target->constrain_observable(context, value_id, empty, recorder);
}

// Keep conversion shape queries out of the equal-type relation path's frame.
IREE_ATTRIBUTE_NOINLINE bool
loom_low_lower_matrix_fragment_has_numeric_carrier_relation(
    loom_low_lower_context_t* context, const loom_value_relation_t* relation) {
  if (relation->kind != LOOM_VALUE_RELATION_ELEMENTWISE) {
    return false;
  }
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_type_t source_type =
      loom_module_value_type(module, relation->source_value_id);
  const loom_type_t destination_type =
      loom_module_value_type(module, relation->destination_value_id);
  uint64_t source_elements = 0;
  uint64_t destination_elements = 0;
  return loom_type_is_vector(source_type) &&
         loom_type_is_vector(destination_type) &&
         loom_type_static_element_count(source_type, &source_elements) &&
         loom_type_static_element_count(destination_type,
                                        &destination_elements) &&
         source_elements == destination_elements;
}

void loom_low_lower_matrix_fragment_pin_value(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_context_t* context, loom_value_id_t value_id,
    loom_low_lower_representation_recorder_t* recorder) {
  loom_vector_fragment_fact_t fragment;
  if (loom_low_lower_matrix_fragment_accumulator_fact(context, value_id,
                                                      &fragment)) {
    target->constrain_observable(context, value_id, fragment, recorder);
  } else if (loom_low_lower_matrix_fragment_is_fact_free_payload(
                 target, context, value_id)) {
    loom_low_lower_matrix_fragment_pin_fact_free(target, context, value_id,
                                                 recorder);
  }
}

IREE_ATTRIBUTE_NOINLINE void loom_low_lower_matrix_fragment_pin_values(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_context_t* context, const loom_value_id_t* value_ids,
    iree_host_size_t value_count,
    loom_low_lower_representation_recorder_t* recorder) {
  for (iree_host_size_t i = 0; i < value_count; ++i) {
    loom_low_lower_matrix_fragment_pin_value(target, context, value_ids[i],
                                             recorder);
  }
}

bool loom_low_lower_matrix_fragment_relation_admits(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_value_relation_t* relation, bool* out_equal_types) {
  *out_equal_types = false;
  // Matrix instructions define their result representation together with the
  // selected realization. Their tied accumulator/result relation is only exact
  // when the matrix boundary admits it.
  if (source_op->kind == LOOM_OP_VECTOR_MMA &&
      relation->kind == LOOM_VALUE_RELATION_TIED_RESULT) {
    return false;
  }
  if (iree_any_bit_set(relation->flags, LOOM_VALUE_RELATION_FLAG_TYPE_CHANGE)) {
    return false;
  }
  const loom_module_t* module = loom_low_lower_context_module(context);
  *out_equal_types = loom_type_equal(
      loom_module_value_type(module, relation->source_value_id),
      loom_module_value_type(module, relation->destination_value_id));
  return *out_equal_types ||
         loom_low_lower_matrix_fragment_has_numeric_carrier_relation(context,
                                                                     relation);
}

bool loom_low_lower_matrix_fragment_relation(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_context_t* context, const loom_value_relation_t* relation,
    bool equal_types, loom_low_lower_representation_recorder_t* recorder) {
  switch ((loom_value_relation_kind_t)relation->kind) {
    case LOOM_VALUE_RELATION_CFG_ARGUMENT:
    case LOOM_VALUE_RELATION_LOOP_CARRIED:
    case LOOM_VALUE_RELATION_LOOP_BYPASS:
    case LOOM_VALUE_RELATION_REGION_RESULT:
      // Control-flow transport may temporarily lose fragment facts at raw
      // carrier values. Equal source types preserve the representation; an
      // unrelated carrier remains absent from the sparse plan until a matrix
      // boundary constrains its component. A lane-dependent seed that no
      // plan-aware producer built enters in the source-visible map.
      if (loom_low_lower_matrix_fragment_is_fact_free_payload(
              target, context, relation->source_value_id) &&
          !loom_low_lower_matrix_fragment_has_aware_producer(
              context, relation->source_value_id)) {
        loom_low_lower_matrix_fragment_pin_fact_free(
            target, context, relation->source_value_id, recorder);
      }
      return true;
    default:
      break;
  }
  const bool fact_free_payloads = iree_any_bit_set(
      target->capabilities,
      LOOM_LOW_LOWER_MATRIX_FRAGMENT_CAPABILITY_FACT_FREE_PAYLOADS);
  loom_vector_fragment_fact_t destination_fragment;
  const bool destination_has_fact =
      loom_low_lower_matrix_fragment_accumulator_fact(
          context, relation->destination_value_id, &destination_fragment);
  if (!destination_has_fact && !fact_free_payloads) {
    return false;
  }
  loom_vector_fragment_fact_t source_fragment;
  if (loom_low_lower_matrix_fragment_accumulator_fact(
          context, relation->source_value_id, &source_fragment)) {
    if (destination_has_fact) {
      return loom_vector_fragment_facts_match_accumulator_contract(
          source_fragment, destination_fragment);
    }
    // A lanewise result that lost the facts of its accumulator operand stays
    // in that operand's realization.
    return fact_free_payloads &&
           (relation->kind == LOOM_VALUE_RELATION_ELEMENTWISE ||
            relation->kind == LOOM_VALUE_RELATION_SELECT_PAYLOAD);
  }
  if ((relation->kind != LOOM_VALUE_RELATION_ELEMENTWISE &&
       relation->kind != LOOM_VALUE_RELATION_SELECT_PAYLOAD) ||
      loom_low_lower_matrix_fragment_is_coordinate_invariant(
          context, relation->source_value_id)) {
    return false;
  }
  if (fact_free_payloads) {
    // A lanewise operation, numeric carrier changes included, computes the
    // same lanes in any realization, so a fact-free source built where the
    // plan is honored shares the destination's realization; any other source
    // presents the source-visible map. Both decisions depend only on the
    // producer.
    if (loom_low_lower_matrix_fragment_has_aware_producer(
            context, relation->source_value_id)) {
      return true;
    }
    if (destination_has_fact) {
      target->constrain_observable(context, relation->destination_value_id,
                                   destination_fragment, recorder);
    } else {
      loom_low_lower_matrix_fragment_pin_fact_free(
          target, context, relation->destination_value_id, recorder);
    }
    return false;
  }
  if (equal_types && loom_low_lower_representation_component_is_constrained(
                         recorder, relation->source_value_id)) {
    return true;
  }
  target->constrain_observable(context, relation->destination_value_id,
                               destination_fragment, recorder);
  return false;
}

bool loom_low_lower_matrix_fragment_observe_alias(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_value_id_t data = loom_vector_fragment_data(source_op);
  const loom_value_id_t result = loom_vector_fragment_result(source_op);
  loom_vector_fragment_fact_t data_fragment;
  loom_vector_fragment_fact_t result_fragment;
  if (!loom_low_lower_matrix_fragment_accumulator_fact(context, result,
                                                       &result_fragment)) {
    return true;
  }
  const bool data_has_fact = loom_low_lower_matrix_fragment_accumulator_fact(
      context, data, &data_fragment);
  if (data_has_fact && loom_vector_fragment_facts_match_accumulator_contract(
                           data_fragment, result_fragment)) {
    return true;
  }
  if (loom_low_lower_matrix_fragment_is_coordinate_invariant(context, data)) {
    return true;
  }
  // Raw control-flow carriers lose fragment facts at a meet with a fact-free
  // seed while still holding accumulators, and lowering treats the fragment
  // as an alias of its payload, so the two share one realization.
  const bool joins =
      iree_any_bit_set(
          target->capabilities,
          LOOM_LOW_LOWER_MATRIX_FRAGMENT_CAPABILITY_FACT_FREE_PAYLOADS)
          ? !data_has_fact &&
                loom_low_lower_matrix_fragment_has_aware_producer(context, data)
          : loom_low_lower_representation_component_is_constrained(recorder,
                                                                   data);
  if (joins) {
    loom_low_lower_representation_record_union(recorder, data, result);
    loom_low_lower_representation_claim_operand(recorder, 0);
  }
  return joins;
}

static void loom_low_lower_matrix_fragment_observe_memory(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const bool is_load = source_op->kind == LOOM_OP_VECTOR_FRAGMENT_LOAD;
  const loom_value_id_t payload =
      is_load ? loom_vector_fragment_load_result(source_op)
              : loom_vector_fragment_store_value(source_op);
  loom_vector_fragment_fact_t fragment;
  if (!loom_low_lower_matrix_fragment_accumulator_fact(context, payload,
                                                       &fragment)) {
    return;
  }
  if (!is_load &&
      loom_vector_fragment_store_role(source_op) != LOOM_VECTOR_ROLE_RESULT) {
    target->constrain_observable(context, payload, fragment, recorder);
    return;
  }
  loom_low_representation_candidate_t
      candidates[LOOM_LOW_LOWER_MATRIX_FRAGMENT_MEMORY_CANDIDATE_CAPACITY];
  iree_host_size_t candidate_count = 0;
  if (target->memory_realizations != NULL) {
    iree_status_t status = target->memory_realizations(
        context, source_op, candidates, IREE_ARRAYSIZE(candidates),
        &candidate_count);
    if (!iree_status_is_ok(status)) {
      loom_low_lower_representation_record_failure(recorder, status);
      return;
    }
  }
  if (candidate_count != 0) {
    loom_low_lower_representation_record_candidates(
        recorder, payload, candidates, candidate_count);
  } else {
    target->constrain_observable(context, payload, fragment, recorder);
  }
}

void loom_low_lower_matrix_fragment_observe_boundary(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    uint8_t action, loom_low_lower_representation_boundary_flags_t flags,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  switch ((loom_low_lower_matrix_fragment_action_t)action) {
    case LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE:
      if (iree_any_bit_set(
              flags, LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_OPERANDS)) {
        loom_low_lower_matrix_fragment_pin_values(
            target, context, loom_op_const_operands(source_op),
            source_op->operand_count, recorder);
        for (uint16_t i = 0; i < source_op->operand_count; ++i) {
          loom_low_lower_representation_claim_operand(recorder, i);
        }
      }
      if (iree_any_bit_set(
              flags, LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS)) {
        loom_low_lower_matrix_fragment_pin_values(
            target, context, loom_op_const_results(source_op),
            source_op->result_count, recorder);
      }
      return;
    case LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_MEMORY:
      loom_low_lower_matrix_fragment_observe_memory(target, context, source_op,
                                                    recorder);
      if (source_op->kind == LOOM_OP_VECTOR_FRAGMENT_STORE) {
        loom_low_lower_representation_claim_operand(recorder, 0);
      }
      return;
    case LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_MMA:
      target->observe_mma(context, source_op, recorder);
      loom_low_lower_representation_claim_operand(recorder, 2);
      return;
    case LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_FRAGMENT:
      // A lane-built payload presents the source-visible coordinate map.
      if (!loom_low_lower_matrix_fragment_observe_alias(target, context,
                                                        source_op, recorder)) {
        loom_low_lower_matrix_fragment_pin_value(
            target, context, loom_vector_fragment_result(source_op), recorder);
      }
      return;
    case LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_SELECT:
      // Both select forms have condition/payload/payload operands. A splatted
      // vector predicate canonicalizes to whole-value scf.select, but a
      // lane-varying scalar condition still fixes physical lane ownership.
      if (!loom_low_lower_matrix_fragment_is_coordinate_invariant(
              context, loom_op_const_operands(source_op)[0])) {
        loom_low_lower_matrix_fragment_pin_values(
            target, context, loom_op_const_operands(source_op) + 1, 2,
            recorder);
        loom_low_lower_matrix_fragment_pin_values(
            target, context, loom_op_const_results(source_op), 1, recorder);
      }
      return;
    case LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_COUNT_:
      break;
  }
  IREE_ASSERT_UNREACHABLE("unknown matrix fragment representation action");
}

void loom_low_lower_matrix_fragment_observe_callable_boundary(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_representation_callable_boundary_kind_t kind,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  switch (kind) {
    case LOOM_LOW_LOWER_REPRESENTATION_CALLABLE_DEFINITION: {
      const loom_func_like_t function =
          loom_func_like_const_cast(module, source_op);
      uint16_t argument_count = 0;
      const loom_value_id_t* argument_ids =
          loom_func_like_arg_ids(function, &argument_count);
      loom_low_lower_matrix_fragment_pin_values(target, context, argument_ids,
                                                argument_count, recorder);
      return;
    }
    case LOOM_LOW_LOWER_REPRESENTATION_CALLABLE_CALL: {
      const loom_call_like_t call =
          loom_call_like_const_cast(module, source_op);
      const loom_value_slice_t operands = loom_call_like_operands(call);
      const loom_value_slice_t results = loom_call_like_results(call);
      loom_low_lower_matrix_fragment_pin_values(
          target, context, operands.values, operands.count, recorder);
      loom_low_lower_matrix_fragment_pin_values(target, context, results.values,
                                                results.count, recorder);
      return;
    }
    case LOOM_LOW_LOWER_REPRESENTATION_CALLABLE_EXIT:
      loom_low_lower_matrix_fragment_pin_values(
          target, context, loom_op_const_operands(source_op),
          source_op->operand_count, recorder);
      return;
  }
  IREE_ASSERT_UNREACHABLE("unknown callable representation boundary kind");
}

void loom_low_lower_matrix_fragment_observe_unclaimed_operand(
    const loom_low_lower_matrix_fragment_representation_target_t* target,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    uint16_t source_operand_index,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_value_id_t value_id =
      loom_op_const_operands(source_op)[source_operand_index];
  const loom_type_t type =
      loom_module_value_type(loom_low_lower_context_module(context), value_id);
  if (loom_type_is_vector(type)) {
    loom_low_lower_matrix_fragment_pin_value(target, context, value_id,
                                             recorder);
  }
}
