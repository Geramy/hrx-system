// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/lower/source_representation.h"

#include "iree/base/internal/math.h"
#include "loom/analysis/contract_vector.h"
#include "loom/codegen/low/lower/matrix_fragment_representation.h"
#include "loom/codegen/low/lower/source_call.h"
#include "loom/ops/index/carrier.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/fragment.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/target/arch/amdgpu/lower/fragment_memory/plan.h"
#include "loom/target/arch/amdgpu/lower/matrix.h"
#include "loom/target/arch/amdgpu/lower/matrix_fragment.h"
#include "loom/target/arch/amdgpu/lower/matrix_fragment_state.h"
#include "loom/target/arch/amdgpu/lower/source_integer_representation.h"
#include "loom/target/arch/amdgpu/lower/source_value_analysis.h"
#include "loom/target/arch/amdgpu/lower/types.h"
#include "loom/target/arch/amdgpu/matrix/contract.h"

static_assert(LOOM_AMDGPU_ADDRESS_REPRESENTATION_NARROW >
                  LOOM_AMDGPU_MATRIX_RESULT_REPRESENTATION_MAX_ID,
              "AMDGPU representation namespaces must not overlap");
static_assert(LOOM_AMDGPU_NARROW_INTEGER_REPRESENTATION_LOW_BITS >
                  LOOM_AMDGPU_ADDRESS_REPRESENTATION_WIDE,
              "AMDGPU representation namespaces must not overlap");

// Target boundary actions above the shared matrix fragment actions.
typedef enum loom_amdgpu_source_representation_action_e {
  LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_LOOP = 12,
  LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_CAST = 13,
  LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC = 14,
  LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_SHIFT = 15,
} loom_amdgpu_source_representation_action_t;
static_assert(
    (uint8_t)LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_FLEXIBLE_RESULT >=
        (uint8_t)LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_COUNT_,
    "AMDGPU representation action namespaces must not overlap");
static_assert(
    (uint8_t)LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_LOOP >
        (uint8_t)
            LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_TRANSPORT_PAYLOAD,
    "AMDGPU representation action namespaces must not overlap");

static bool loom_amdgpu_matrix_representation_matches_fragment(
    const loom_value_fact_table_t* fact_table, loom_type_t payload_type,
    loom_vector_fragment_fact_t fragment,
    loom_amdgpu_matrix_result_representation_id_t representation_id) {
  const loom_amdgpu_matrix_result_representation_t* representation =
      loom_amdgpu_matrix_result_representation_at(representation_id);
  if (representation == NULL || fact_table == NULL) {
    return false;
  }
  const loom_amdgpu_matrix_fragment_layout_t* layout =
      loom_amdgpu_matrix_fragment_layout_for_kind(
          (loom_amdgpu_matrix_fragment_layout_kind_t)
              representation->fragment_layout_kind);
  if (layout == NULL) {
    return false;
  }
  const loom_matrix_fragment_role_layout_t* role_layout =
      loom_matrix_fragment_role_layout(layout,
                                       LOOM_CONTRACT_OPERAND_ROLE_RESULT);
  loom_scalar_type_t element_type = LOOM_SCALAR_TYPE_NONE;
  if (role_layout == NULL ||
      !loom_amdgpu_matrix_fragment_scalar_type_from_numeric(
          (loom_amdgpu_matrix_numeric_type_t)representation->numeric_type,
          &element_type)) {
    return false;
  }
  const loom_scalar_type_t payload_element_type =
      loom_type_element_type(payload_type);
  uint64_t payload_element_count = 0;
  const bool packed_f32_coordinates =
      element_type == LOOM_SCALAR_TYPE_F32 &&
      (payload_element_type == LOOM_SCALAR_TYPE_F16 ||
       payload_element_type == LOOM_SCALAR_TYPE_BF16) &&
      loom_type_static_element_count(payload_type, &payload_element_count) &&
      payload_element_count == role_layout->payload_element_count;
  if (!packed_f32_coordinates &&
      !loom_amdgpu_matrix_fragment_payload_matches_role_storage(
          payload_type, element_type, role_layout)) {
    return false;
  }
  return loom_amdgpu_matrix_fragment_tile_shape_matches(
      fact_table,
      loom_amdgpu_matrix_fragment_source_tile_shape(
          layout, LOOM_CONTRACT_OPERAND_ROLE_RESULT, representation->flags),
      LOOM_CONTRACT_OPERAND_ROLE_RESULT,
      loom_vector_fragment_fact_block_value(fragment),
      loom_vector_fragment_fact_row_value(fragment),
      loom_vector_fragment_fact_column_value(fragment));
}

static void loom_amdgpu_matrix_representation_record_available(
    loom_low_lower_context_t* context, loom_value_id_t value_id,
    loom_vector_fragment_fact_t fragment, uint64_t available_bits,
    loom_low_lower_representation_recorder_t* recorder) {
  loom_low_representation_candidate_t
      candidates[LOOM_AMDGPU_MATRIX_RESULT_REPRESENTATION_MAX_ID];
  iree_host_size_t candidate_count = 0;
  const loom_value_fact_table_t* fact_table =
      loom_low_lower_context_fact_table(context);
  const loom_type_t payload_type =
      loom_module_value_type(loom_low_lower_context_module(context), value_id);
  available_bits &= ~UINT64_C(1);
  uint64_t observed_coordinates = 0;
  while (available_bits != 0) {
    const loom_amdgpu_matrix_result_representation_id_t representation_id =
        (loom_amdgpu_matrix_result_representation_id_t)
            iree_math_count_trailing_zeros_u64(available_bits);
    available_bits &= available_bits - 1u;
    if (!loom_amdgpu_matrix_representation_matches_fragment(
            fact_table, payload_type, fragment, representation_id)) {
      continue;
    }
    const loom_amdgpu_matrix_result_coordinate_id_t coordinates =
        loom_amdgpu_matrix_result_representation_at(representation_id)
            ->coordinate_id;
    const uint64_t coordinate_bit = UINT64_C(1) << coordinates;
    if ((observed_coordinates & coordinate_bit) != 0) {
      continue;
    }
    observed_coordinates |= coordinate_bit;
    candidates[candidate_count++] = (loom_low_representation_candidate_t){
        .representation = coordinates,
    };
  }
  if (candidate_count != 0) {
    loom_low_lower_representation_record_candidates(
        recorder, value_id, candidates, candidate_count);
  }
}

static void loom_amdgpu_matrix_representation_constrain_canonical(
    loom_low_lower_context_t* context, loom_value_id_t value_id,
    loom_vector_fragment_fact_t fragment,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_amdgpu_matrix_fragment_contract_candidates_t* contracts = NULL;
  iree_status_t status =
      loom_amdgpu_matrix_fragment_contract_candidates(context, &contracts);
  if (!iree_status_is_ok(status)) {
    loom_low_lower_representation_record_failure(recorder, status);
    return;
  }
  if (contracts != NULL) {
    loom_amdgpu_matrix_representation_record_available(
        context, value_id, fragment,
        contracts->canonical_result_representation_bits, recorder);
  }
}

static void loom_amdgpu_address_representation_constrain_value(
    loom_low_lower_context_t* context, loom_value_id_t value_id,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_type_t type = loom_module_value_type(module, value_id);
  if (!loom_amdgpu_type_is_address_scalar(type) ||
      loom_low_lower_representation_component_is_constrained(recorder,
                                                             value_id)) {
    return;
  }

  const bool needs_wide = loom_amdgpu_source_address_value_needs_64bit(
      module, loom_low_lower_context_fact_table(context), value_id, type);
  loom_low_representation_candidate_t candidates[2];
  iree_host_size_t candidate_count = 0;
  if (!needs_wide) {
    candidates[candidate_count++] = (loom_low_representation_candidate_t){
        .representation = LOOM_AMDGPU_ADDRESS_REPRESENTATION_NARROW,
    };
  }
  candidates[candidate_count++] = (loom_low_representation_candidate_t){
      .representation = LOOM_AMDGPU_ADDRESS_REPRESENTATION_WIDE,
      .cost = {.runtime = needs_wide ? 0u : 1u},
  };
  loom_low_lower_representation_record_candidates(recorder, value_id,
                                                  candidates, candidate_count);
}

static void loom_amdgpu_address_representation_observe_loop(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_value_fact_table_t* facts =
      loom_low_lower_context_fact_table(context);
  const loom_value_id_t* operands = loom_op_const_operands(source_op);
  const bool is_signed = loom_type_element_type(loom_module_value_type(
                             module, operands[0])) == LOOM_SCALAR_TYPE_INDEX;
  bool needs_wide = false;
  for (uint16_t i = 0; i < 3; ++i) {
    const loom_value_facts_t operand_facts =
        loom_value_fact_table_lookup(facts, operands[i]);
    // Counted index control compares signed values. A positive u32 payload
    // needs its zero-extended high word even when storage can remain narrow.
    needs_wide |=
        is_signed
            ? loom_index_facts_carrier_bitwidth(operand_facts, 32, 64) == 64
            : !loom_value_facts_fit_unsigned_bit_count(operand_facts, 32);
  }
  if (!needs_wide) {
    return;
  }
  const loom_block_t* body =
      loom_region_const_entry_block(loom_scf_for_body(source_op));
  const loom_low_representation_candidate_t candidate = {
      .representation = LOOM_AMDGPU_ADDRESS_REPRESENTATION_WIDE,
  };
  loom_low_lower_representation_record_candidates(recorder, body->arg_ids[0],
                                                  &candidate, 1);
}

static void loom_amdgpu_address_representation_observe_cast(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_value_id_t input = loom_index_cast_input(source_op);
  const loom_value_id_t result = loom_index_cast_result(source_op);
  if (loom_type_element_type(loom_module_value_type(module, input)) !=
          LOOM_SCALAR_TYPE_I64 ||
      loom_type_element_type(loom_module_value_type(module, result)) !=
          LOOM_SCALAR_TYPE_INDEX) {
    return;
  }
  const loom_value_facts_t facts = loom_value_fact_table_lookup(
      loom_low_lower_context_fact_table(context), input);
  if (loom_value_facts_fit_signed_bit_count(facts, 32) ||
      loom_value_facts_fit_unsigned_bit_count(facts, 32)) {
    return;
  }
  // An explicit wide payload establishes its width even when the full signed
  // interval is indistinguishable from an unknown native index parameter.
  const loom_low_representation_candidate_t candidate = {
      .representation = LOOM_AMDGPU_ADDRESS_REPRESENTATION_WIDE,
  };
  loom_low_lower_representation_record_candidates(recorder, result, &candidate,
                                                  1);
}

static bool loom_amdgpu_address_representation_fits_word(
    loom_value_facts_t facts) {
  return loom_value_facts_fit_signed_bit_count(facts, 32) ||
         loom_value_facts_fit_unsigned_bit_count(facts, 32);
}

static void loom_amdgpu_address_representation_observe_arithmetic(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    uint16_t operand_count,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_value_fact_table_t* facts =
      loom_low_lower_context_fact_table(context);
  // An unknown result range cannot discard an explicitly wide input. Join
  // only unresolved/wide carriers: proven word-sized operands can extend at
  // the consumer, and a bounded result starts an independent component.
  // Shift counts do not participate in the shifted payload's representation.
  const loom_value_id_t* operands = loom_op_const_operands(source_op);
  const loom_value_id_t* results = loom_op_const_results(source_op);
  for (uint16_t r = 0; r < source_op->result_count; ++r) {
    const loom_value_id_t result = results[r];
    if (!loom_amdgpu_type_is_address_scalar(
            loom_module_value_type(module, result)) ||
        loom_amdgpu_address_representation_fits_word(
            loom_value_fact_table_lookup(facts, result))) {
      continue;
    }
    loom_amdgpu_address_representation_constrain_value(context, result,
                                                       recorder);
    for (uint16_t i = 0; i < operand_count; ++i) {
      if (loom_amdgpu_type_is_address_scalar(
              loom_module_value_type(module, operands[i])) &&
          !loom_amdgpu_address_representation_fits_word(
              loom_value_fact_table_lookup(facts, operands[i]))) {
        loom_amdgpu_address_representation_constrain_value(context, operands[i],
                                                           recorder);
        loom_low_lower_representation_record_union(recorder, operands[i],
                                                   result);
      }
    }
  }
}

static bool loom_amdgpu_address_representation_relation_is_exact(
    loom_value_relation_kind_t kind) {
  switch (kind) {
    case LOOM_VALUE_RELATION_TIED_RESULT:
    case LOOM_VALUE_RELATION_VALUE_ALIAS:
    case LOOM_VALUE_RELATION_CFG_ARGUMENT:
    case LOOM_VALUE_RELATION_LOOP_CARRIED:
    case LOOM_VALUE_RELATION_LOOP_BYPASS:
    case LOOM_VALUE_RELATION_REGION_RESULT:
      return true;
    case LOOM_VALUE_RELATION_UNKNOWN:
      return false;
    case LOOM_VALUE_RELATION_FACT_IDENTITY:
      // Fact identity is a refinement boundary, not physical transport.
      // index.assume may intentionally narrow its result while retaining a
      // wide source value for other uses.
      return false;
    case LOOM_VALUE_RELATION_SELECT_PAYLOAD:
      // Select lowering materializes each payload into the result carrier.
      // A shared payload may therefore feed independently placed selects.
      return false;
    case LOOM_VALUE_RELATION_ELEMENTWISE:
    case LOOM_VALUE_RELATION_REFERENCE_SOURCE:
    case LOOM_VALUE_RELATION_COUNT_:
      return false;
  }
  return false;
}

static void loom_amdgpu_matrix_representation_observe_mma(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  loom_amdgpu_matrix_target_configuration_t configuration = {0};
  loom_amdgpu_matrix_target_configuration_initialize(
      loom_amdgpu_target_facts_cast(
          loom_low_lower_context_target_facts(context)),
      loom_low_lower_context_bundle(context), &configuration);
  loom_contract_request_t request = {0};
  loom_contract_diagnostic_t contract_diagnostic = {0};
  if (!loom_contract_request_from_vector_mma_op(
          loom_low_lower_context_module(context),
          loom_low_lower_context_fact_table(context), source_op,
          &configuration.options, &request, &contract_diagnostic)) {
    return;
  }
  const loom_amdgpu_matrix_contract_descriptor_t* descriptor = NULL;
  uint16_t descriptor_ordinal = LOOM_AMDGPU_MATRIX_CONTRACT_ORDINAL_NONE;
  loom_amdgpu_matrix_contract_match_diagnostic_t match_diagnostic = {0};
  if (!loom_amdgpu_matrix_select_contract(
          &request, &configuration, &descriptor, &descriptor_ordinal,
          &contract_diagnostic, &match_diagnostic)) {
    return;
  }
  const loom_amdgpu_matrix_contract_realization_choices_t* choices =
      &descriptor->realization;
  if (choices->canonical_result_representation_id ==
      LOOM_AMDGPU_MATRIX_RESULT_REPRESENTATION_NONE) {
    return;
  }

  const loom_amdgpu_matrix_fragment_contract_candidates_t* contracts = NULL;
  iree_status_t status =
      loom_amdgpu_matrix_fragment_contract_candidates(context, &contracts);
  if (!iree_status_is_ok(status)) {
    loom_low_lower_representation_record_failure(recorder, status);
    return;
  }
  loom_low_representation_candidate_t candidates[2] = {
      {
          .representation = loom_amdgpu_matrix_result_representation_at(
                                choices->canonical_result_representation_id)
                                ->coordinate_id,
      },
  };
  iree_host_size_t candidate_count = 1;
  const loom_amdgpu_matrix_result_representation_id_t alternative =
      choices->operand_exchanged_result_representation_id;
  if (alternative != LOOM_AMDGPU_MATRIX_RESULT_REPRESENTATION_NONE &&
      contracts != NULL &&
      (contracts->exact_result_representation_bits &
       (UINT64_C(1) << alternative)) != 0) {
    candidates[candidate_count++].representation =
        loom_amdgpu_matrix_result_representation_at(alternative)->coordinate_id;
  }
  const loom_value_id_t result = loom_vector_mma_result(source_op);
  loom_low_lower_representation_record_candidates(recorder, result, candidates,
                                                  candidate_count);
  loom_low_lower_representation_record_union(
      recorder, loom_vector_mma_init(source_op), result);
  status = loom_amdgpu_matrix_fragment_record_contract_ordinal(
      context, result, descriptor_ordinal);
  if (!iree_status_is_ok(status)) {
    loom_low_lower_representation_record_failure(recorder, status);
  }
}

static iree_status_t loom_amdgpu_matrix_representation_memory_realizations(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_representation_candidate_t* candidates,
    iree_host_size_t candidate_capacity, iree_host_size_t* out_count) {
  IREE_ASSERT(
      candidate_capacity >=
      (iree_host_size_t)LOOM_AMDGPU_MATRIX_RESULT_REPRESENTATION_MAX_ID);
  return loom_amdgpu_query_accumulator_fragment_memory_coordinates(
      context, source_op, candidates, out_count);
}
static_assert(LOOM_AMDGPU_MATRIX_RESULT_REPRESENTATION_MAX_ID <=
                  LOOM_LOW_LOWER_MATRIX_FRAGMENT_MEMORY_CANDIDATE_CAPACITY,
              "shared fragment memory candidates must hold every AMDGPU "
              "result representation");

// AMDGPU matrix instructions tie init and result, and every lane observation
// selects one of the canonical result coordinate maps.
static const loom_low_lower_matrix_fragment_representation_target_t
    kAmdgpuMatrixFragmentRepresentationTarget = {
        .constrain_observable =
            loom_amdgpu_matrix_representation_constrain_canonical,
        .observe_mma = loom_amdgpu_matrix_representation_observe_mma,
        .memory_realizations =
            loom_amdgpu_matrix_representation_memory_realizations,
        // AMDGPU observable coordinate maps depend on the fragment tile
        // shape, which a fact-free payload no longer carries.
        .capabilities = LOOM_LOW_LOWER_MATRIX_FRAGMENT_CAPABILITY_NONE,
};

static bool loom_amdgpu_source_representation_relation(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, const loom_value_relation_t* relation,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  bool equal_types = false;
  if (!loom_low_lower_matrix_fragment_relation_admits(context, source_op,
                                                      relation, &equal_types)) {
    return false;
  }
  const loom_type_t source_type = loom_module_value_type(
      loom_low_lower_context_module(context), relation->source_value_id);
  if (loom_amdgpu_type_is_address_scalar(source_type) &&
      loom_amdgpu_address_representation_relation_is_exact(relation->kind)) {
    loom_amdgpu_address_representation_constrain_value(
        context, relation->source_value_id, recorder);
    loom_amdgpu_address_representation_constrain_value(
        context, relation->destination_value_id, recorder);
    return true;
  }
  if (loom_amdgpu_type_is_address_scalar(source_type) &&
      relation->kind == LOOM_VALUE_RELATION_SELECT_PAYLOAD) {
    // Payloads retain independent representations and are converted by select
    // lowering, but the result must represent the union of their values.
    loom_amdgpu_address_representation_constrain_value(
        context, relation->destination_value_id, recorder);
    return false;
  }
  switch ((loom_value_relation_kind_t)relation->kind) {
    case LOOM_VALUE_RELATION_FACT_IDENTITY:
    case LOOM_VALUE_RELATION_VALUE_ALIAS:
    case LOOM_VALUE_RELATION_SELECT_PAYLOAD:
      if (loom_amdgpu_source_integer_representation_type_is_narrow(
              source_type)) {
        return true;
      }
      break;
    default:
      break;
  }
  return loom_low_lower_matrix_fragment_relation(
      &kAmdgpuMatrixFragmentRepresentationTarget, context, relation,
      equal_types, recorder);
}

static void loom_amdgpu_source_representation_observe_unclaimed_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, uint16_t source_operand_index,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  loom_low_lower_matrix_fragment_observe_unclaimed_operand(
      &kAmdgpuMatrixFragmentRepresentationTarget, context, source_op,
      source_operand_index, recorder);
}

static void loom_amdgpu_source_representation_observe_boundary(
    void* user_data, uint8_t action,
    loom_low_lower_representation_boundary_flags_t flags,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  if (action >=
          LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_FLEXIBLE_RESULT &&
      action <=
          LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_TRANSPORT_PAYLOAD) {
    loom_amdgpu_source_integer_representation_observe_boundary(
        (loom_amdgpu_source_integer_representation_action_t)action, context,
        source_op, recorder);
    return;
  }
  switch ((loom_amdgpu_source_representation_action_t)action) {
    case LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC:
      loom_amdgpu_address_representation_observe_arithmetic(
          context, source_op, source_op->operand_count, recorder);
      return;
    case LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_SHIFT:
      loom_amdgpu_address_representation_observe_arithmetic(context, source_op,
                                                            1, recorder);
      return;
    case LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_CAST:
      loom_amdgpu_address_representation_observe_cast(context, source_op,
                                                      recorder);
      loom_amdgpu_source_integer_representation_observe_boundary(
          LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_SIGN_EXTENDED_RESULT,
          context, source_op, recorder);
      return;
    case LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_LOOP:
      loom_amdgpu_address_representation_observe_loop(context, source_op,
                                                      recorder);
      return;
    default:
      break;
  }
  if (action == LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_SELECT &&
      !loom_type_is_vector(
          loom_module_value_type(loom_low_lower_context_module(context),
                                 loom_op_const_results(source_op)[0]))) {
    loom_amdgpu_address_representation_observe_arithmetic(
        context, source_op, source_op->operand_count, recorder);
    return;
  }
  IREE_ASSERT(action < LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_COUNT_,
              "unknown AMDGPU representation action");
  loom_low_lower_matrix_fragment_observe_boundary(
      &kAmdgpuMatrixFragmentRepresentationTarget, action, flags, context,
      source_op, recorder);
}

static void loom_amdgpu_source_representation_observe_callable_boundary(
    void* user_data,
    loom_low_lower_representation_callable_boundary_kind_t kind,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  loom_amdgpu_source_integer_representation_observe_callable_boundary(
      kind, context, source_op, recorder);
  loom_low_lower_matrix_fragment_observe_callable_boundary(
      &kAmdgpuMatrixFragmentRepresentationTarget, kind, context, source_op,
      recorder);
  if (kind != LOOM_LOW_LOWER_REPRESENTATION_CALLABLE_CALL) {
    return;
  }
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_call_like_t call = loom_call_like_const_cast(module, source_op);
  const loom_value_slice_t results = loom_call_like_results(call);
  const loom_low_lower_call_interface_t* interface =
      loom_call_like_is_direct_semantic(call)
          ? loom_low_lower_source_call_interface(context, call)
          : NULL;
  if (interface) {
    for (uint16_t i = 0; i < results.count; ++i) {
      if (loom_type_equal(loom_module_value_type(module, results.values[i]),
                          loom_type_scalar(LOOM_SCALAR_TYPE_INDEX)) &&
          loom_low_register_type_unit_count(interface->result_types[i]) == 2) {
        const loom_low_representation_candidate_t candidate = {
            .representation = LOOM_AMDGPU_ADDRESS_REPRESENTATION_WIDE};
        loom_low_lower_representation_record_candidates(
            recorder, results.values[i], &candidate, 1);
      }
    }
  }
}

static const loom_low_lower_representation_boundary_t
    kAmdgpuSourceRepresentationBoundaries[] = {
        {LOOM_OP_SCALAR_SITOFP,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_SIGNED_CONVERSION,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_OPERANDS},
        {LOOM_OP_SCALAR_UITOFP,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_UNSIGNED_CONVERSION,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_OPERANDS},
        {LOOM_OP_SCALAR_FPTOSI,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_SIGNED_CONVERSION,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS},
        {LOOM_OP_SCALAR_FPTOUI,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_UNSIGNED_CONVERSION,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS},
        {LOOM_OP_SCALAR_EXTSI,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_SIGNED_CONVERSION,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_SCALAR_EXTUI,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_UNSIGNED_CONVERSION,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_SCALAR_TRUNCI,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_FLEXIBLE_RESULT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS},
        {LOOM_OP_SCALAR_BITCAST,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_FLEXIBLE_RESULT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS},
        {LOOM_OP_SCALAR_CONSTANT,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_CONSTANT_RESULT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS},
        {LOOM_OP_SCF_FOR, LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_LOOP,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_SCF_SELECT, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_SELECT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_VIEW_LOAD,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_FLEXIBLE_RESULT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS},
        {LOOM_OP_VIEW_ATOMIC_CMPXCHG,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_SIGN_EXTENDED_RESULT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS},
        {LOOM_OP_VIEW_ATOMIC_LOAD,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_SIGN_EXTENDED_RESULT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS},
        {LOOM_OP_VECTOR_EXTRACT,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_FLEXIBLE_RESULT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS},
        {LOOM_OP_VECTOR_FRAGMENT_LOAD,
         LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_MEMORY,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_VECTOR_FRAGMENT_STORE,
         LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_MEMORY,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_VECTOR_SELECT, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_SELECT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_VECTOR_EXTSI, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_EXTUI, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_TRUNCI, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_FPTOSI, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_FPTOUI, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_BITCAST,
         LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_MMA, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_MMA,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_VECTOR_FRAGMENT,
         LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_FRAGMENT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_VECTOR_FRAGMENT_REPACK,
         LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_OPERANDS |
             LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS},
        {LOOM_OP_INDEX_CAST,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_CAST,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS},
        {LOOM_OP_INDEX_ADD,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_SUB,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_MUL,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_SCALE,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_DIV,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_REM,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_DIVREM,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_MIN,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_MAX,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_MADD,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_ANDI,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_ORI,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_XORI,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_ARITHMETIC,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_SHLI,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_SHIFT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_SHRSI,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_SHIFT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_INDEX_SHRUI,
         LOOM_AMDGPU_SOURCE_REPRESENTATION_ACTION_ADDRESS_SHIFT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_KERNEL_SUBGROUP_SHUFFLE,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_TRANSPORT_PAYLOAD,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_KERNEL_SUBGROUP_BROADCAST,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_TRANSPORT_PAYLOAD,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_KERNEL_SUBGROUP_BROADCAST_FIRST,
         LOOM_AMDGPU_SOURCE_INTEGER_REPRESENTATION_ACTION_TRANSPORT_PAYLOAD,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
};
static const loom_low_lower_representation_boundary_span_t
    kAmdgpuSourceRepresentationBoundarySpans[LOOM_DIALECT_KERNEL -
                                             LOOM_DIALECT_SCALAR + 1] = {
        [LOOM_DIALECT_SCALAR - LOOM_DIALECT_SCALAR] = {0, 9},
        [LOOM_DIALECT_SCF - LOOM_DIALECT_SCALAR] = {9, 2},
        [LOOM_DIALECT_VIEW - LOOM_DIALECT_SCALAR] = {11, 3},
        [LOOM_DIALECT_VECTOR - LOOM_DIALECT_SCALAR] = {14, 13},
        [LOOM_DIALECT_INDEX - LOOM_DIALECT_SCALAR] = {27, 17},
        [LOOM_DIALECT_KERNEL - LOOM_DIALECT_SCALAR] = {44, 3},
};
static_assert(9 + 2 + 3 + 13 + 17 + 3 ==
                  IREE_ARRAYSIZE(kAmdgpuSourceRepresentationBoundaries),
              "AMDGPU representation spans must cover every boundary");
static_assert((loom_op_kind_t)LOOM_OP_SCALAR_SITOFP <
                      (loom_op_kind_t)LOOM_OP_SCALAR_UITOFP &&
                  (loom_op_kind_t)LOOM_OP_SCALAR_UITOFP <
                      (loom_op_kind_t)LOOM_OP_SCALAR_FPTOSI &&
                  (loom_op_kind_t)LOOM_OP_SCALAR_FPTOSI <
                      (loom_op_kind_t)LOOM_OP_SCALAR_FPTOUI &&
                  (loom_op_kind_t)LOOM_OP_SCALAR_FPTOUI <
                      (loom_op_kind_t)LOOM_OP_SCALAR_EXTSI &&
                  (loom_op_kind_t)LOOM_OP_SCALAR_EXTSI <
                      (loom_op_kind_t)LOOM_OP_SCALAR_EXTUI &&
                  (loom_op_kind_t)LOOM_OP_SCALAR_EXTUI <
                      (loom_op_kind_t)LOOM_OP_SCALAR_TRUNCI &&
                  (loom_op_kind_t)LOOM_OP_SCALAR_TRUNCI <
                      (loom_op_kind_t)LOOM_OP_SCALAR_BITCAST &&
                  (loom_op_kind_t)LOOM_OP_SCALAR_BITCAST <
                      (loom_op_kind_t)LOOM_OP_SCALAR_CONSTANT &&
                  (loom_op_kind_t)LOOM_OP_SCALAR_CONSTANT <
                      (loom_op_kind_t)LOOM_OP_SCF_FOR &&
                  (loom_op_kind_t)LOOM_OP_SCF_FOR <
                      (loom_op_kind_t)LOOM_OP_SCF_SELECT &&
                  (loom_op_kind_t)LOOM_OP_SCF_SELECT <
                      (loom_op_kind_t)LOOM_OP_VIEW_LOAD &&
                  (loom_op_kind_t)LOOM_OP_VIEW_LOAD <
                      (loom_op_kind_t)LOOM_OP_VIEW_ATOMIC_CMPXCHG &&
                  (loom_op_kind_t)LOOM_OP_VIEW_ATOMIC_CMPXCHG <
                      (loom_op_kind_t)LOOM_OP_VIEW_ATOMIC_LOAD &&
                  (loom_op_kind_t)LOOM_OP_VIEW_ATOMIC_LOAD <
                      (loom_op_kind_t)LOOM_OP_VECTOR_EXTRACT &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_EXTRACT <
                      (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT_LOAD &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT_LOAD <
                      (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT_STORE &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT_STORE <
                      (loom_op_kind_t)LOOM_OP_VECTOR_SELECT &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_SELECT <
                      (loom_op_kind_t)LOOM_OP_VECTOR_EXTSI &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_EXTSI <
                      (loom_op_kind_t)LOOM_OP_VECTOR_EXTUI &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_EXTUI <
                      (loom_op_kind_t)LOOM_OP_VECTOR_TRUNCI &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_TRUNCI <
                      (loom_op_kind_t)LOOM_OP_VECTOR_FPTOSI &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_FPTOSI <
                      (loom_op_kind_t)LOOM_OP_VECTOR_FPTOUI &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_FPTOUI <
                      (loom_op_kind_t)LOOM_OP_VECTOR_BITCAST &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_BITCAST <
                      (loom_op_kind_t)LOOM_OP_VECTOR_MMA &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_MMA <
                      (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT <
                      (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT_REPACK &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT_REPACK <
                      (loom_op_kind_t)LOOM_OP_INDEX_CAST &&
                  (loom_op_kind_t)LOOM_OP_INDEX_CAST <
                      (loom_op_kind_t)LOOM_OP_INDEX_ANDI &&
                  (loom_op_kind_t)LOOM_OP_INDEX_ANDI <
                      (loom_op_kind_t)LOOM_OP_INDEX_ORI &&
                  (loom_op_kind_t)LOOM_OP_INDEX_ORI <
                      (loom_op_kind_t)LOOM_OP_INDEX_XORI &&
                  (loom_op_kind_t)LOOM_OP_INDEX_XORI <
                      (loom_op_kind_t)LOOM_OP_KERNEL_SUBGROUP_SHUFFLE &&
                  (loom_op_kind_t)LOOM_OP_KERNEL_SUBGROUP_SHUFFLE <
                      (loom_op_kind_t)LOOM_OP_KERNEL_SUBGROUP_BROADCAST &&
                  (loom_op_kind_t)LOOM_OP_KERNEL_SUBGROUP_BROADCAST <
                      (loom_op_kind_t)LOOM_OP_KERNEL_SUBGROUP_BROADCAST_FIRST,
              "AMDGPU representation boundaries must remain ordered");
static_assert(
    (loom_op_kind_t)LOOM_OP_INDEX_CAST < (loom_op_kind_t)LOOM_OP_INDEX_ADD &&
        (loom_op_kind_t)LOOM_OP_INDEX_ADD < (loom_op_kind_t)LOOM_OP_INDEX_SUB &&
        (loom_op_kind_t)LOOM_OP_INDEX_SUB < (loom_op_kind_t)LOOM_OP_INDEX_MUL &&
        (loom_op_kind_t)LOOM_OP_INDEX_MUL <
            (loom_op_kind_t)LOOM_OP_INDEX_SCALE &&
        (loom_op_kind_t)LOOM_OP_INDEX_SCALE <
            (loom_op_kind_t)LOOM_OP_INDEX_DIV &&
        (loom_op_kind_t)LOOM_OP_INDEX_DIV < (loom_op_kind_t)LOOM_OP_INDEX_REM &&
        (loom_op_kind_t)LOOM_OP_INDEX_REM <
            (loom_op_kind_t)LOOM_OP_INDEX_DIVREM &&
        (loom_op_kind_t)LOOM_OP_INDEX_DIVREM <
            (loom_op_kind_t)LOOM_OP_INDEX_MIN &&
        (loom_op_kind_t)LOOM_OP_INDEX_MIN < (loom_op_kind_t)LOOM_OP_INDEX_MAX &&
        (loom_op_kind_t)LOOM_OP_INDEX_MAX <
            (loom_op_kind_t)LOOM_OP_INDEX_MADD &&
        (loom_op_kind_t)LOOM_OP_INDEX_MADD < (loom_op_kind_t)LOOM_OP_INDEX_ANDI,
    "AMDGPU index arithmetic boundaries must remain ordered");
static_assert((loom_op_kind_t)LOOM_OP_INDEX_XORI <
                      (loom_op_kind_t)LOOM_OP_INDEX_SHLI &&
                  (loom_op_kind_t)LOOM_OP_INDEX_SHLI <
                      (loom_op_kind_t)LOOM_OP_INDEX_SHRSI &&
                  (loom_op_kind_t)LOOM_OP_INDEX_SHRSI <
                      (loom_op_kind_t)LOOM_OP_INDEX_SHRUI,
              "AMDGPU index arithmetic boundaries must remain ordered");

static const loom_low_lower_representation_provider_t
    kAmdgpuSourceRepresentationProvider = {
        .relation = loom_amdgpu_source_representation_relation,
        .observe_boundary = loom_amdgpu_source_representation_observe_boundary,
        .observe_callable_boundary =
            loom_amdgpu_source_representation_observe_callable_boundary,
        .observe_unclaimed_operand =
            loom_amdgpu_source_representation_observe_unclaimed_operand,
        .boundaries = kAmdgpuSourceRepresentationBoundaries,
        .boundary_spans = kAmdgpuSourceRepresentationBoundarySpans,
        .boundary_count = IREE_ARRAYSIZE(kAmdgpuSourceRepresentationBoundaries),
        .boundary_dialect_base_id = LOOM_DIALECT_SCALAR,
        .boundary_dialect_count =
            IREE_ARRAYSIZE(kAmdgpuSourceRepresentationBoundarySpans),
        .relation_mask = LOOM_VALUE_RELATION_MASK_ALL,
};

const loom_low_lower_source_plan_observer_t
    loom_amdgpu_source_representation_observer = {
        .begin = loom_low_lower_representation_observer_begin,
        .observe = loom_low_lower_representation_observer_observe,
        .end = loom_low_lower_representation_observer_end,
        .user_data = (void*)&kAmdgpuSourceRepresentationProvider,
};
