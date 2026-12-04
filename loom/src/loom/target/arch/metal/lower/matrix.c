// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/lower/matrix.h"

#include "loom/analysis/matrix_fragment_layout.h"
#include "loom/target/arch/metal/descriptors/descriptors.h"

// Apple GPUs execute 32-wide SIMD-groups; an 8x8 simdgroup_matrix holds two
// elements of each fragment per lane.
#define LOOM_METAL_SIMDGROUP_MATRIX_SIZE 8
#define LOOM_METAL_SIMDGROUP_SIZE 32u
#define LOOM_METAL_SIMDGROUP_MATRIX_LANE_ELEMENTS 2u

iree_status_t loom_metal_descriptor_matrix_options(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    loom_contract_vector_mma_options_t* out_options) {
  (void)user_data;
  (void)environment;
  (void)rule;
  *out_options = (loom_contract_vector_mma_options_t){
      .k_group_size = 1,
      .fragment =
          (loom_contract_fragment_t){
              .atom_bits = LOOM_CONTRACT_FRAGMENT_SUBGROUP_LANE,
              .subgroup_size = LOOM_METAL_SIMDGROUP_SIZE,
          },
      .capability_class = LOOM_CONTRACT_CAPABILITY_CLASS_MATRIX,
      .policy = LOOM_LOWERING_POLICY_REFERENCE_ALLOWED,
  };
  return iree_ok_status();
}

static bool loom_metal_matrix_operand_is_native(
    const loom_contract_operand_t* operand,
    loom_contract_numeric_type_t numeric_type) {
  return operand->numeric_type == numeric_type &&
         operand->payload_element_count ==
             LOOM_METAL_SIMDGROUP_MATRIX_LANE_ELEMENTS;
}

// air.simdgroup_matrix_8x8_multiply_accumulate accepts f16 x f16 + f32,
// f32 x f32 + f32 and f16 x f16 + f16.
static bool loom_metal_matrix_types_are_native(
    const loom_contract_request_t* request) {
  const loom_contract_numeric_type_t input = request->lhs.numeric_type;
  const loom_contract_numeric_type_t accumulator =
      request->accumulator.numeric_type;
  if (input != LOOM_CONTRACT_NUMERIC_F16 &&
      input != LOOM_CONTRACT_NUMERIC_F32) {
    return false;
  }
  if (accumulator != LOOM_CONTRACT_NUMERIC_F32 &&
      !(input == LOOM_CONTRACT_NUMERIC_F16 &&
        accumulator == LOOM_CONTRACT_NUMERIC_F16)) {
    return false;
  }
  return loom_metal_matrix_operand_is_native(&request->lhs, input) &&
         loom_metal_matrix_operand_is_native(&request->rhs, input) &&
         loom_metal_matrix_operand_is_native(&request->accumulator,
                                             accumulator) &&
         loom_metal_matrix_operand_is_native(&request->result, accumulator);
}

#define LOOM_METAL_TERM(source, destination, divisor, modulus, multiplier)    \
  {                                                                           \
      .source_dimension = LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_##source, \
      .destination_dimension =                                                \
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_##destination,            \
      .source_divisor = (divisor),                                            \
      .source_modulus = (modulus),                                            \
      .destination_multiplier = (multiplier),                                 \
  }

// Wave32 16x16x16 layout in which lane L holds lhs row L%16 and rhs column
// L%16 over all of K, and the accumulator holds column L%16 at rows
// 2*e + L/16. The distributed reference executes vector.mma in this layout
// with SIMD-group shuffles.
static const loom_matrix_fragment_coordinate_projection_term_t
    kLoomMetalWave32Terms[] = {
        // lhs forward, inverse.
        LOOM_METAL_TERM(PARTICIPANT, ROW, 1, 16, 1),
        LOOM_METAL_TERM(VALUE, REDUCTION, 1, 0, 1),
        LOOM_METAL_TERM(ROW, PARTICIPANT, 1, 0, 1),
        LOOM_METAL_TERM(REDUCTION, VALUE, 1, 0, 1),
        // rhs forward, inverse.
        LOOM_METAL_TERM(PARTICIPANT, COLUMN, 1, 16, 1),
        LOOM_METAL_TERM(VALUE, REDUCTION, 1, 0, 1),
        LOOM_METAL_TERM(COLUMN, PARTICIPANT, 1, 0, 1),
        LOOM_METAL_TERM(REDUCTION, VALUE, 1, 0, 1),
        // result forward, inverse.
        LOOM_METAL_TERM(PARTICIPANT, COLUMN, 1, 16, 1),
        LOOM_METAL_TERM(PARTICIPANT, ROW, 16, 2, 1),
        LOOM_METAL_TERM(VALUE, ROW, 1, 0, 2),
        LOOM_METAL_TERM(COLUMN, PARTICIPANT, 1, 0, 1),
        LOOM_METAL_TERM(ROW, PARTICIPANT, 1, 2, 16),
        LOOM_METAL_TERM(ROW, VALUE, 2, 0, 1),
};

static const loom_matrix_fragment_coordinate_projection_plan_t
    kLoomMetalWave32Plans[] = {
        {.terms = &kLoomMetalWave32Terms[0],
         .forward_term_count = 2,
         .inverse_term_count = 2},
        {.terms = &kLoomMetalWave32Terms[4],
         .forward_term_count = 2,
         .inverse_term_count = 2},
        {.terms = &kLoomMetalWave32Terms[8],
         .forward_term_count = 3,
         .inverse_term_count = 3},
};

static const loom_matrix_fragment_role_layout_t kLoomMetalWave32Roles[] = {
    {.register_count = 8,
     .element_bit_count = 16,
     .payload_element_count = 16,
     .coordinate_element_count = 16,
     .coordinate_element_stride = 1,
     .packed_element_axis = LOOM_MATRIX_FRAGMENT_AXIS_REDUCTION,
     .coordinate_projection_plan = &kLoomMetalWave32Plans[0]},
    {.register_count = 8,
     .element_bit_count = 16,
     .payload_element_count = 16,
     .coordinate_element_count = 16,
     .coordinate_element_stride = 1,
     .packed_element_axis = LOOM_MATRIX_FRAGMENT_AXIS_REDUCTION,
     .coordinate_projection_plan = &kLoomMetalWave32Plans[1]},
    {.register_count = 8,
     .element_bit_count = 32,
     .payload_element_count = 8,
     .coordinate_element_count = 8,
     .coordinate_element_stride = 1,
     .packed_element_axis = LOOM_MATRIX_FRAGMENT_AXIS_COUNT,
     .coordinate_projection_plan = &kLoomMetalWave32Plans[2]},
};

static const loom_matrix_fragment_layout_t kLoomMetalWave32Layout = {
    .kind = 1,
    .wave_size = LOOM_METAL_SIMDGROUP_SIZE,
    .tile_shape = {.block_count = 1,
                   .result_row_count = 16,
                   .result_column_count = 16,
                   .reduction_count = 16},
    .lhs = &kLoomMetalWave32Roles[0],
    .rhs = &kLoomMetalWave32Roles[1],
    .accumulator = &kLoomMetalWave32Roles[2],
    .result = &kLoomMetalWave32Roles[2],
};

static bool loom_metal_matrix_is_wave32_request(
    const loom_contract_request_t* request) {
  const loom_contract_shape_t* shape = &request->shape;
  return shape->block_count == 1 && shape->m == 16 && shape->n == 16 &&
         shape->k == 16 && request->lhs.payload_element_count == 16 &&
         request->rhs.payload_element_count == 16 &&
         request->accumulator.payload_element_count == 8 &&
         request->result.payload_element_count == 8;
}

iree_status_t loom_metal_descriptor_matrix_query(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    const loom_op_t* source_op, const loom_contract_request_t* contract_request,
    loom_target_contract_query_result_t* out_result) {
  (void)user_data;
  *out_result = loom_target_contract_query_result_empty();
  if (contract_request->kind != LOOM_CONTRACT_KIND_MATRIX_MULTIPLY ||
      contract_request->capability_class !=
          LOOM_CONTRACT_CAPABILITY_CLASS_MATRIX) {
    return loom_low_lower_descriptor_matrix_reject(
        environment, rule, source_op, IREE_SV("matrix_request"),
        LOOM_CONTRACT_REJECTION_INVALID_REQUEST, 0, 0, out_result);
  }
  if (loom_metal_matrix_is_wave32_request(contract_request)) {
    IREE_RETURN_IF_ERROR(loom_low_lower_descriptor_matrix_reject(
        environment, rule, source_op, IREE_SV("simdgroup_matrix_8x8x8_shape"),
        LOOM_CONTRACT_REJECTION_SHAPE, 0, 0, out_result));
    out_result->selected_matrix_fragment_layout = &kLoomMetalWave32Layout;
    return iree_ok_status();
  }
  const loom_contract_shape_t* shape = &contract_request->shape;
  if (shape->block_count != 1 || shape->m != LOOM_METAL_SIMDGROUP_MATRIX_SIZE ||
      shape->n != LOOM_METAL_SIMDGROUP_MATRIX_SIZE ||
      shape->k != LOOM_METAL_SIMDGROUP_MATRIX_SIZE) {
    return loom_low_lower_descriptor_matrix_reject(
        environment, rule, source_op, IREE_SV("simdgroup_matrix_8x8x8_shape"),
        LOOM_CONTRACT_REJECTION_SHAPE, 0, 0, out_result);
  }
  if (!loom_metal_matrix_types_are_native(contract_request)) {
    return loom_low_lower_descriptor_matrix_reject(
        environment, rule, source_op, IREE_SV("simdgroup_matrix_operand_types"),
        LOOM_CONTRACT_REJECTION_NUMERIC, 0, 0, out_result);
  }
  const loom_low_descriptor_t* descriptor =
      loom_low_descriptor_set_descriptor_at(
          environment->descriptor_set,
          METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUP_MATRIX_MMA);
  if (descriptor == NULL) {
    return loom_low_lower_descriptor_matrix_reject(
        environment, rule, source_op, IREE_SV("descriptor_set_packet"),
        LOOM_CONTRACT_REJECTION_CAPABILITY, 0, 0, out_result);
  }
  out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_LEGAL;
  out_result->selected_descriptor = descriptor;
  return iree_ok_status();
}
