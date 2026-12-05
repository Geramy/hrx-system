// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/fragment_legalization.h"

#include <stdint.h>

#include "loom/ir/module.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/target/arch/metal/lower/matrix.h"

#define LOOM_METAL_WAVE32_TILE 16
#define LOOM_METAL_WAVE32_SOURCE_ELEMENTS 16
#define LOOM_METAL_WAVE32_RESULT_ELEMENTS 8

static bool loom_metal_value_is_index_constant(const loom_module_t* module,
                                               loom_value_id_t value,
                                               int64_t expected) {
  const loom_value_t* record = loom_module_value(module, value);
  if (loom_value_is_block_arg(record)) {
    return false;
  }
  const loom_op_t* def = loom_value_def_op(record);
  if (!def || !loom_index_constant_isa(def)) {
    return false;
  }
  const loom_attribute_t attr = loom_index_constant_value(def);
  return attr.kind == LOOM_ATTR_I64 && attr.i64 == expected;
}

static bool loom_metal_is_wave32_payload(loom_type_t type,
                                         uint64_t element_count) {
  return loom_type_is_vector(type) && loom_type_rank(type) == 1 &&
         loom_type_is_all_static(type) &&
         loom_type_dim(type, 0) == element_count;
}

typedef struct loom_metal_fragment_access_t {
  loom_value_id_t view;
  // Logical origin of the 16x16 tile along the two view axes.
  loom_value_id_t origin[2];
} loom_metal_fragment_access_t;

// Materializes the two-axis origin of a fragment memory op, building constants
// for static indices.
static iree_status_t loom_metal_fragment_access(
    loom_rewriter_t* rewriter, const loom_op_t* op, loom_location_id_t location,
    loom_metal_fragment_access_t* out_access, bool* out_supported) {
  *out_supported = false;
  const loom_memory_access_t access =
      loom_memory_access_cast(rewriter->module, op);
  const loom_value_id_t view = loom_memory_access_view(access);
  const loom_type_t view_type = loom_module_value_type(rewriter->module, view);
  if (!loom_type_is_view(view_type) || loom_type_rank(view_type) != 2) {
    return iree_ok_status();
  }
  const loom_value_slice_t dynamic = loom_memory_access_dynamic_indices(access);
  const loom_attribute_t static_attr =
      loom_memory_access_static_indices(access);
  const loom_i64_array_t statics = static_attr.kind == LOOM_ATTR_ABSENT
                                       ? loom_i64_array_empty()
                                       : loom_attr_as_i64_array(static_attr);
  iree_host_size_t next_dynamic = 0;
  for (uint8_t axis = 0; axis < 2; ++axis) {
    const bool is_static =
        statics.count == 2 && statics.values[axis] != INT64_MIN;
    if (!is_static) {
      if (next_dynamic >= dynamic.count) {
        return iree_ok_status();
      }
      out_access->origin[axis] = dynamic.values[next_dynamic++];
      continue;
    }
    loom_op_t* constant = NULL;
    IREE_RETURN_IF_ERROR(loom_index_constant_build(
        &rewriter->builder, loom_attr_i64(statics.values[axis]),
        loom_type_scalar(LOOM_SCALAR_TYPE_INDEX), location, &constant));
    out_access->origin[axis] = loom_index_constant_result(constant);
  }
  out_access->view = view;
  *out_supported = true;
  return iree_ok_status();
}

typedef struct loom_metal_wave32_lane_t {
  // lane % 16: the lhs row, rhs column and result column owned by the lane.
  loom_value_id_t column;
  // lane / 16: the result row parity owned by the lane.
  loom_value_id_t half;
} loom_metal_wave32_lane_t;

static iree_status_t loom_metal_index_constant(loom_builder_t* builder,
                                               int64_t value,
                                               loom_location_id_t location,
                                               loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_constant_build(
      builder, loom_attr_i64(value), loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      location, &op));
  *out_value = loom_index_constant_result(op);
  return iree_ok_status();
}

static iree_status_t loom_metal_index_add(loom_builder_t* builder,
                                          loom_value_id_t lhs,
                                          loom_value_id_t rhs,
                                          loom_location_id_t location,
                                          loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_add_build(
      builder, lhs, rhs, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX), location,
      &op));
  *out_value = loom_index_add_result(op);
  return iree_ok_status();
}

static iree_status_t loom_metal_wave32_lane(
    loom_builder_t* builder, loom_location_id_t location,
    loom_metal_wave32_lane_t* out_lane) {
  const loom_type_t index_type = loom_type_scalar(LOOM_SCALAR_TYPE_INDEX);
  loom_op_t* lane_op = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_subgroup_lane_id_build(builder, index_type,
                                                          location, &lane_op));
  const loom_value_id_t lane = loom_kernel_subgroup_lane_id_result(lane_op);
  loom_value_id_t sixteen = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_index_constant(
      builder, LOOM_METAL_WAVE32_TILE, location, &sixteen));
  loom_op_t* rem_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_index_rem_build(builder, lane, sixteen, location, &rem_op));
  loom_op_t* div_op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_index_div_build(builder, lane, sixteen, location, &div_op));
  *out_lane = (loom_metal_wave32_lane_t){
      .column = loom_index_rem_result(rem_op),
      .half = loom_index_div_result(div_op),
  };
  return iree_ok_status();
}

static iree_status_t loom_metal_view_load(loom_builder_t* builder,
                                          loom_value_id_t view,
                                          const loom_value_id_t indices[2],
                                          loom_type_t element_type,
                                          loom_location_id_t location,
                                          loom_value_id_t* out_value) {
  const int64_t dynamic[2] = {INT64_MIN, INT64_MIN};
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_view_load_build(builder, 0, 0, view, indices, 2,
                                            dynamic, 2, 0, 0, element_type,
                                            location, &op));
  *out_value = loom_view_load_result(op);
  return iree_ok_status();
}

// Row of result element |element|: origin + 2 * element + lane / 16.
static iree_status_t loom_metal_wave32_result_row(
    loom_builder_t* builder, loom_value_id_t origin,
    const loom_metal_wave32_lane_t* lane, int64_t element,
    loom_location_id_t location, loom_value_id_t* out_row) {
  loom_value_id_t offset = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_metal_index_constant(builder, 2 * element, location, &offset));
  loom_value_id_t row = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_metal_index_add(builder, origin, offset, location, &row));
  return loom_metal_index_add(builder, row, lane->half, location, out_row);
}

static iree_status_t loom_metal_rewrite_fragment_load(loom_rewriter_t* rewriter,
                                                      loom_op_t* op,
                                                      bool* out_rewritten) {
  *out_rewritten = false;
  const loom_module_t* module = rewriter->module;
  const loom_vector_role_t role = loom_vector_fragment_load_role(op);
  const loom_value_id_t result = loom_vector_fragment_load_result(op);
  const loom_type_t result_type = loom_module_value_type(module, result);
  const bool is_source =
      role == LOOM_VECTOR_ROLE_LHS || role == LOOM_VECTOR_ROLE_RHS;
  const uint64_t element_count = is_source ? LOOM_METAL_WAVE32_SOURCE_ELEMENTS
                                           : LOOM_METAL_WAVE32_RESULT_ELEMENTS;
  if (loom_vector_fragment_load_blocks_is_present(op) ||
      loom_vector_fragment_load_auxiliary(op).count != 0 ||
      !loom_metal_is_wave32_payload(result_type, element_count) ||
      !loom_metal_value_is_index_constant(
          module, loom_vector_fragment_load_rows(op), LOOM_METAL_WAVE32_TILE) ||
      !loom_metal_value_is_index_constant(module,
                                          loom_vector_fragment_load_columns(op),
                                          LOOM_METAL_WAVE32_TILE)) {
    return iree_ok_status();
  }
  const loom_value_id_t view = loom_vector_fragment_load_view(op);
  const loom_scalar_type_t element_type = loom_type_element_type(result_type);
  if (loom_type_element_type(loom_module_value_type(module, view)) !=
      element_type) {
    return iree_ok_status();
  }

  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_location_id_t location = op->location;
  loom_metal_fragment_access_t access = {0};
  bool supported = false;
  IREE_RETURN_IF_ERROR(
      loom_metal_fragment_access(rewriter, op, location, &access, &supported));
  if (!supported) {
    return iree_ok_status();
  }
  loom_metal_wave32_lane_t lane = {0};
  IREE_RETURN_IF_ERROR(loom_metal_wave32_lane(builder, location, &lane));

  loom_value_id_t elements[LOOM_METAL_WAVE32_SOURCE_ELEMENTS];
  for (uint64_t e = 0; e < element_count; ++e) {
    loom_value_id_t indices[2];
    if (role == LOOM_VECTOR_ROLE_LHS) {
      // lhs[m, k]: row origin + lane % 16, reduction origin + e.
      IREE_RETURN_IF_ERROR(loom_metal_index_add(
          builder, access.origin[0], lane.column, location, &indices[0]));
      loom_value_id_t k = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(
          loom_metal_index_constant(builder, (int64_t)e, location, &k));
      IREE_RETURN_IF_ERROR(loom_metal_index_add(builder, access.origin[1], k,
                                                location, &indices[1]));
    } else if (role == LOOM_VECTOR_ROLE_RHS) {
      // rhs[k, n]: reduction origin + e, column origin + lane % 16.
      loom_value_id_t k = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(
          loom_metal_index_constant(builder, (int64_t)e, location, &k));
      IREE_RETURN_IF_ERROR(loom_metal_index_add(builder, access.origin[0], k,
                                                location, &indices[0]));
      IREE_RETURN_IF_ERROR(loom_metal_index_add(
          builder, access.origin[1], lane.column, location, &indices[1]));
    } else {
      IREE_RETURN_IF_ERROR(loom_metal_wave32_result_row(
          builder, access.origin[0], &lane, (int64_t)e, location, &indices[0]));
      IREE_RETURN_IF_ERROR(loom_metal_index_add(
          builder, access.origin[1], lane.column, location, &indices[1]));
    }
    IREE_RETURN_IF_ERROR(loom_metal_view_load(builder, access.view, indices,
                                              loom_type_scalar(element_type),
                                              location, &elements[e]));
  }
  loom_op_t* payload = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_from_elements_build(
      builder, elements, element_count, result_type, location, &payload));
  loom_op_t* fragment = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_fragment_build(
      builder, 0, role, loom_vector_from_elements_result(payload),
      LOOM_VALUE_ID_INVALID, loom_vector_fragment_load_rows(op),
      loom_vector_fragment_load_columns(op), NULL, 0, NULL, 0, result_type,
      location, &fragment));
  const loom_value_id_t replacement = loom_vector_fragment_result(fragment);
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement, 1));
  *out_rewritten = true;
  return iree_ok_status();
}

static iree_status_t loom_metal_rewrite_fragment_store(
    loom_rewriter_t* rewriter, loom_op_t* op, bool* out_rewritten) {
  *out_rewritten = false;
  const loom_module_t* module = rewriter->module;
  const loom_value_id_t value = loom_vector_fragment_store_value(op);
  const loom_type_t value_type = loom_module_value_type(module, value);
  if (loom_vector_fragment_store_role(op) != LOOM_VECTOR_ROLE_RESULT ||
      loom_vector_fragment_store_blocks_is_present(op) ||
      !loom_metal_is_wave32_payload(value_type,
                                    LOOM_METAL_WAVE32_RESULT_ELEMENTS) ||
      !loom_metal_value_is_index_constant(module,
                                          loom_vector_fragment_store_rows(op),
                                          LOOM_METAL_WAVE32_TILE) ||
      !loom_metal_value_is_index_constant(
          module, loom_vector_fragment_store_columns(op),
          LOOM_METAL_WAVE32_TILE)) {
    return iree_ok_status();
  }
  const loom_value_id_t view = loom_vector_fragment_store_view(op);
  const loom_scalar_type_t element_type = loom_type_element_type(value_type);
  const loom_scalar_type_t view_element_type =
      loom_type_element_type(loom_module_value_type(module, view));
  // A narrower view element selects the store-boundary conversion as an
  // ordinary rounding fptrunc of each element.
  const bool narrows = element_type == LOOM_SCALAR_TYPE_F32 &&
                       (view_element_type == LOOM_SCALAR_TYPE_F16 ||
                        view_element_type == LOOM_SCALAR_TYPE_BF16);
  if (view_element_type != element_type && !narrows) {
    return iree_ok_status();
  }

  loom_builder_t* builder = &rewriter->builder;
  loom_builder_set_before(builder, op);
  const loom_location_id_t location = op->location;
  loom_metal_fragment_access_t access = {0};
  bool supported = false;
  IREE_RETURN_IF_ERROR(
      loom_metal_fragment_access(rewriter, op, location, &access, &supported));
  if (!supported) {
    return iree_ok_status();
  }
  loom_metal_wave32_lane_t lane = {0};
  IREE_RETURN_IF_ERROR(loom_metal_wave32_lane(builder, location, &lane));
  loom_value_id_t column = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_index_add(builder, access.origin[1],
                                            lane.column, location, &column));
  const int64_t dynamic[2] = {INT64_MIN, INT64_MIN};
  for (int64_t e = 0; e < LOOM_METAL_WAVE32_RESULT_ELEMENTS; ++e) {
    loom_op_t* extract = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_extract_build(
        builder, value, NULL, 0, &e, 1, loom_type_scalar(element_type),
        location, &extract));
    loom_value_id_t element = loom_vector_extract_result(extract);
    if (narrows) {
      loom_op_t* truncate = NULL;
      IREE_RETURN_IF_ERROR(loom_scalar_fptrunc_build(
          builder, 0, element, loom_type_scalar(element_type),
          loom_type_scalar(view_element_type), location, &truncate));
      element = loom_scalar_fptrunc_result(truncate);
    }
    loom_value_id_t indices[2] = {LOOM_VALUE_ID_INVALID, column};
    IREE_RETURN_IF_ERROR(loom_metal_wave32_result_row(
        builder, access.origin[0], &lane, e, location, &indices[0]));
    loom_op_t* store = NULL;
    IREE_RETURN_IF_ERROR(loom_view_store_build(builder, 0, 0, element,
                                               access.view, indices, 2, dynamic,
                                               2, 0, 0, location, &store));
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, op));
  *out_rewritten = true;
  return iree_ok_status();
}

// After the reference vector.mma has consumed a fragment, only lane extracts
// remain and the wrapper is an identity on its data. Forwarding the data lets
// lane programs eliminate the wide payload, which has no AIR vector carrier.
// Fragments that still reach a matrix consumer, possibly through loop-carried
// values, keep their wrapper and its facts.
typedef enum loom_metal_fragment_users_e {
  LOOM_METAL_FRAGMENT_USERS_EXTRACTS_ONLY = 0,
  LOOM_METAL_FRAGMENT_USERS_MATRIX = 1,
  LOOM_METAL_FRAGMENT_USERS_OTHER = 2,
} loom_metal_fragment_users_t;

static loom_metal_fragment_users_t loom_metal_fragment_users(
    const loom_module_t* module, const loom_op_t* op) {
  const loom_value_t* result =
      loom_module_value(module, loom_vector_fragment_result(op));
  loom_metal_fragment_users_t users = LOOM_METAL_FRAGMENT_USERS_EXTRACTS_ONLY;
  const loom_use_t* use = NULL;
  loom_value_for_each_use(result, use) {
    const loom_op_t* user = loom_use_user_op(*use);
    if (loom_vector_mma_isa(user)) {
      return LOOM_METAL_FRAGMENT_USERS_MATRIX;
    }
    if (!loom_vector_extract_isa(user)) {
      users = LOOM_METAL_FRAGMENT_USERS_OTHER;
    }
  }
  return users;
}

static iree_status_t loom_metal_forward_fragment_data(
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  if (context->mode != LOOM_TARGET_LEGALIZATION_MODE_FINAL ||
      loom_vector_fragment_params(op).count != 0) {
    *out_result = (loom_target_legalizer_result_t){
        .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
    };
    return iree_ok_status();
  }
  switch (loom_metal_fragment_users(context->module, op)) {
    case LOOM_METAL_FRAGMENT_USERS_MATRIX:
      *out_result = (loom_target_legalizer_result_t){
          .action = LOOM_TARGET_LEGALIZER_ACTION_DEFER,
      };
      return iree_ok_status();
    case LOOM_METAL_FRAGMENT_USERS_OTHER:
      *out_result = (loom_target_legalizer_result_t){
          .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
      };
      return iree_ok_status();
    case LOOM_METAL_FRAGMENT_USERS_EXTRACTS_ONLY:
      break;
  }
  const loom_value_id_t data = loom_vector_fragment_data(op);
  IREE_RETURN_IF_ERROR(loom_rewriter_replace_all_uses_and_erase(
      context->rewriter, op, &data, 1));
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN,
  };
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Wave32 vector.mma on simdgroup_matrix
//===----------------------------------------------------------------------===//
//
// A 16x16x16 wave32 product is four 8x8 output tiles, each two native 8x8x8
// steps over K. Apple's 8x8 fragment gives lane l row r(l) = (l/2)%4 + 4*(l/16)
// and columns 2*q(l) and 2*q(l)+1 with q(l) = l%2 + 2*((l/8)%2). Operands move
// between the two layouts with SIMD-group shuffles.
//
// Wave32 lanes 16h..16h+15 compute the result rows of parity h from their own
// lhs and rhs copies, which need not match the other half's. Output tile
// (h, j) therefore holds the rows of parity h and columns 8j..8j+7, and reads
// its operands only from half h: native row r of tile h is wave32 row
// 2*((r + 4h) % 8) + h. Rotating tile 1 by four rows places the two halves'
// copies of a result element in opposite native halves, so one shuffle per
// element serves both.

typedef struct loom_metal_wave32_mma_lanes_t {
  // i1: lane / 16 == 0.
  loom_value_id_t low_half;
  // i1: lane % 2 == 0.
  loom_value_id_t even;
  // i1: (lane / 8) % 2 == 1, the result tile column of a wave32 lane.
  loom_value_id_t high_column_tile;
  // i1: (lane / 2) % 4 == t, the native row within a half of the tile.
  loom_value_id_t row_round[4];
  // i1: q == u, the native column pair.
  loom_value_id_t column_pair[4];
  // i32 wave32 lane holding the lhs row of this lane's native row in tile h.
  loom_value_id_t lhs_source[2];
  // i32 wave32 lane 16*h + 8*j + 2*q + e holding rhs and accumulator column
  // 8*j + 2*q + e of half h.
  loom_value_id_t column_source[2][2][2];
  // i32 native lane holding wave32 result element r of this lane.
  loom_value_id_t result_source[8];
} loom_metal_wave32_mma_lanes_t;

typedef struct loom_metal_mma_builder_t {
  loom_builder_t* builder;
  loom_location_id_t location;
} loom_metal_mma_builder_t;

static iree_status_t loom_metal_mma_constant(loom_metal_mma_builder_t* b,
                                             int64_t value,
                                             loom_value_id_t* out_value) {
  return loom_metal_index_constant(b->builder, value, b->location, out_value);
}

static iree_status_t loom_metal_mma_add(loom_metal_mma_builder_t* b,
                                        loom_value_id_t lhs,
                                        loom_value_id_t rhs,
                                        loom_value_id_t* out_value) {
  return loom_metal_index_add(b->builder, lhs, rhs, b->location, out_value);
}

static iree_status_t loom_metal_mma_add_constant(loom_metal_mma_builder_t* b,
                                                 loom_value_id_t lhs,
                                                 int64_t rhs,
                                                 loom_value_id_t* out_value) {
  if (rhs == 0) {
    *out_value = lhs;
    return iree_ok_status();
  }
  loom_value_id_t constant = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_mma_constant(b, rhs, &constant));
  return loom_metal_mma_add(b, lhs, constant, out_value);
}

static iree_status_t loom_metal_mma_scale(loom_metal_mma_builder_t* b,
                                          loom_value_id_t value, int64_t scale,
                                          loom_value_id_t* out_value) {
  if (scale == 1) {
    *out_value = value;
    return iree_ok_status();
  }
  loom_value_id_t constant = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_mma_constant(b, scale, &constant));
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_index_mul_build(b->builder, value, constant, b->location, &op));
  *out_value = loom_index_mul_result(op);
  return iree_ok_status();
}

// (value / divisor) % modulus, or value / divisor when modulus is zero.
static iree_status_t loom_metal_mma_digit(loom_metal_mma_builder_t* b,
                                          loom_value_id_t value,
                                          int64_t divisor, int64_t modulus,
                                          loom_value_id_t* out_value) {
  loom_value_id_t quotient = value;
  if (divisor != 1) {
    loom_value_id_t constant = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_mma_constant(b, divisor, &constant));
    loom_op_t* op = NULL;
    IREE_RETURN_IF_ERROR(
        loom_index_div_build(b->builder, value, constant, b->location, &op));
    quotient = loom_index_div_result(op);
  }
  if (modulus == 0) {
    *out_value = quotient;
    return iree_ok_status();
  }
  loom_value_id_t constant = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_mma_constant(b, modulus, &constant));
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_index_rem_build(b->builder, quotient, constant, b->location, &op));
  *out_value = loom_index_rem_result(op);
  return iree_ok_status();
}

static iree_status_t loom_metal_mma_equals(loom_metal_mma_builder_t* b,
                                           loom_value_id_t value,
                                           int64_t expected,
                                           loom_value_id_t* out_value) {
  loom_value_id_t constant = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_mma_constant(b, expected, &constant));
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_cmp_build(b->builder,
                                            LOOM_INDEX_CMP_PREDICATE_EQ, value,
                                            constant, b->location, &op));
  *out_value = loom_index_cmp_result(op);
  return iree_ok_status();
}

static iree_status_t loom_metal_mma_lane_i32(loom_metal_mma_builder_t* b,
                                             loom_value_id_t value,
                                             loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_index_cast_build(
      b->builder, value, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), b->location, &op));
  *out_value = loom_index_cast_result(op);
  return iree_ok_status();
}

static iree_status_t loom_metal_mma_lanes(loom_metal_mma_builder_t* b,
                                          loom_metal_wave32_mma_lanes_t* out) {
  loom_op_t* lane_op = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_subgroup_lane_id_build(
      b->builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX), b->location,
      &lane_op));
  const loom_value_id_t lane = loom_kernel_subgroup_lane_id_result(lane_op);
  loom_value_id_t half = LOOM_VALUE_ID_INVALID;
  loom_value_id_t bit0 = LOOM_VALUE_ID_INVALID;
  loom_value_id_t round = LOOM_VALUE_ID_INVALID;
  loom_value_id_t column_tile = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_mma_digit(b, lane, 16, 0, &half));
  IREE_RETURN_IF_ERROR(loom_metal_mma_digit(b, lane, 1, 2, &bit0));
  IREE_RETURN_IF_ERROR(loom_metal_mma_digit(b, lane, 2, 4, &round));
  IREE_RETURN_IF_ERROR(loom_metal_mma_digit(b, lane, 8, 2, &column_tile));
  IREE_RETURN_IF_ERROR(loom_metal_mma_equals(b, half, 0, &out->low_half));
  IREE_RETURN_IF_ERROR(loom_metal_mma_equals(b, bit0, 0, &out->even));
  IREE_RETURN_IF_ERROR(
      loom_metal_mma_equals(b, column_tile, 1, &out->high_column_tile));

  // Column pair q = bit0 + 2*column_tile; the native row is round + 4*half.
  loom_value_id_t pair = LOOM_VALUE_ID_INVALID;
  loom_value_id_t column_tile2 = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_mma_scale(b, column_tile, 2, &column_tile2));
  IREE_RETURN_IF_ERROR(loom_metal_mma_add(b, bit0, column_tile2, &pair));
  for (int64_t t = 0; t < 4; ++t) {
    IREE_RETURN_IF_ERROR(
        loom_metal_mma_equals(b, round, t, &out->row_round[t]));
    IREE_RETURN_IF_ERROR(
        loom_metal_mma_equals(b, pair, t, &out->column_pair[t]));
  }

  // Native row r of tile h is wave32 row 2*((r + 4h) % 8) + h, held by wave32
  // lane 16*h plus that row: 2*round + 8*half for h = 0 and
  // 2*round + 8*(1 - half) + 17 for h = 1.
  loom_value_id_t other_half = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_mma_add_constant(b, half, 1, &other_half));
  IREE_RETURN_IF_ERROR(loom_metal_mma_digit(b, other_half, 1, 2, &other_half));
  loom_value_id_t round2 = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_mma_scale(b, round, 2, &round2));
  const loom_value_id_t halves[2] = {half, other_half};
  for (int64_t h = 0; h < 2; ++h) {
    loom_value_id_t half8 = LOOM_VALUE_ID_INVALID;
    loom_value_id_t source = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_mma_scale(b, halves[h], 8, &half8));
    IREE_RETURN_IF_ERROR(loom_metal_mma_add(b, round2, half8, &source));
    IREE_RETURN_IF_ERROR(loom_metal_mma_add_constant(b, source, 17 * h, &source));
    IREE_RETURN_IF_ERROR(
        loom_metal_mma_lane_i32(b, source, &out->lhs_source[h]));
  }

  loom_value_id_t column = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_mma_scale(b, pair, 2, &column));
  for (int64_t h = 0; h < 2; ++h) {
    for (int64_t j = 0; j < 2; ++j) {
      for (int64_t e = 0; e < 2; ++e) {
        loom_value_id_t source = LOOM_VALUE_ID_INVALID;
        IREE_RETURN_IF_ERROR(loom_metal_mma_add_constant(
            b, column, 16 * h + 8 * j + e, &source));
        IREE_RETURN_IF_ERROR(
            loom_metal_mma_lane_i32(b, source, &out->column_source[h][j][e]));
      }
    }
  }

  // Wave32 result element r of a lane in half p is native row (r + 4p) % 8 of
  // tile p, at the lane's column pair (lane/2)%4 = |round|. The native lane
  // holding row rn and column pair qn is qn%2 + 2*(rn%4) + 8*(qn/2) +
  // 16*(rn/4), so the source is round%2 + 8*(round/2) + 2*(r%4) +
  // 16*((r/4) xor p).
  loom_value_id_t round_low = LOOM_VALUE_ID_INVALID;
  loom_value_id_t round_high = LOOM_VALUE_ID_INVALID;
  loom_value_id_t round_base = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_mma_digit(b, round, 1, 2, &round_low));
  IREE_RETURN_IF_ERROR(loom_metal_mma_digit(b, round, 2, 0, &round_high));
  IREE_RETURN_IF_ERROR(loom_metal_mma_scale(b, round_high, 8, &round_high));
  IREE_RETURN_IF_ERROR(
      loom_metal_mma_add(b, round_low, round_high, &round_base));
  for (int64_t r = 0; r < 8; ++r) {
    loom_value_id_t half16 = LOOM_VALUE_ID_INVALID;
    loom_value_id_t source = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_mma_scale(b, halves[r / 4], 16, &half16));
    IREE_RETURN_IF_ERROR(loom_metal_mma_add(b, round_base, half16, &source));
    IREE_RETURN_IF_ERROR(
        loom_metal_mma_add_constant(b, source, 2 * (r % 4), &source));
    IREE_RETURN_IF_ERROR(
        loom_metal_mma_lane_i32(b, source, &out->result_source[r]));
  }
  return iree_ok_status();
}

static iree_status_t loom_metal_mma_extract(loom_metal_mma_builder_t* b,
                                            loom_value_id_t vector,
                                            int64_t element,
                                            loom_type_t element_type,
                                            loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_extract_build(b->builder, vector, NULL, 0,
                                                 &element, 1, element_type,
                                                 b->location, &op));
  *out_value = loom_vector_extract_result(op);
  return iree_ok_status();
}

static iree_status_t loom_metal_mma_select(loom_metal_mma_builder_t* b,
                                           loom_value_id_t condition,
                                           loom_value_id_t true_value,
                                           loom_value_id_t false_value,
                                           loom_type_t type,
                                           loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_scf_select_build(
      b->builder, condition, true_value, false_value, type, b->location, &op));
  *out_value = loom_scf_select_result(op);
  return iree_ok_status();
}

static iree_status_t loom_metal_mma_pack(loom_metal_mma_builder_t* b,
                                         const loom_value_id_t* elements,
                                         iree_host_size_t count,
                                         loom_type_t type,
                                         loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_from_elements_build(
      b->builder, elements, count, type, b->location, &op));
  *out_value = loom_vector_from_elements_result(op);
  return iree_ok_status();
}

static iree_status_t loom_metal_mma_shuffle(loom_metal_mma_builder_t* b,
                                            loom_value_id_t value,
                                            loom_value_id_t source_lane,
                                            loom_type_t type,
                                            loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_subgroup_broadcast_build(
      b->builder, value, source_lane, type, b->location, &op));
  *out_value = loom_kernel_subgroup_broadcast_result(op);
  return iree_ok_status();
}

// Selects values[s] for the one-hot condition s; values[3] is the remaining
// case and conditions[3] is not read.
static iree_status_t loom_metal_mma_select4(loom_metal_mma_builder_t* b,
                                            const loom_value_id_t conditions[4],
                                            const loom_value_id_t values[4],
                                            loom_type_t type,
                                            loom_value_id_t* out_value) {
  loom_value_id_t value = values[3];
  for (int s = 2; s >= 0; --s) {
    IREE_RETURN_IF_ERROR(loom_metal_mma_select(b, conditions[s], values[s],
                                               value, type, &value));
  }
  *out_value = value;
  return iree_ok_status();
}

// elements[index] for lanes in the low half of the SIMD-group and
// elements[index + offset] for lanes in the high half.
static iree_status_t loom_metal_mma_half_element(
    loom_metal_mma_builder_t* b, const loom_metal_wave32_mma_lanes_t* lanes,
    const loom_value_id_t* elements, int64_t index, int64_t offset,
    loom_type_t type, loom_value_id_t* out_value) {
  return loom_metal_mma_select(b, lanes->low_half, elements[index],
                               elements[index + offset], type, out_value);
}

static iree_status_t loom_metal_mma_fragment(
    loom_metal_mma_builder_t* b, loom_vector_role_t role, loom_value_id_t data,
    loom_value_id_t extent, loom_type_t type, loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_fragment_build(
      b->builder, 0, role, data, LOOM_VALUE_ID_INVALID, extent, extent, NULL, 0,
      NULL, 0, type, b->location, &op));
  *out_value = loom_vector_fragment_result(op);
  return iree_ok_status();
}

// A splat accumulator is the same in every layout.
static bool loom_metal_mma_init_is_splat(const loom_module_t* module,
                                         loom_value_id_t init) {
  const loom_value_t* value = loom_module_value(module, init);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* def = loom_value_def_op(value);
  if (def && loom_vector_fragment_isa(def)) {
    value = loom_module_value(module, loom_vector_fragment_data(def));
    if (loom_value_is_block_arg(value)) {
      return false;
    }
    def = loom_value_def_op(value);
  }
  return def && (loom_vector_splat_isa(def) || loom_vector_splatf_isa(def));
}

static iree_status_t loom_metal_rewrite_wave32_mma(loom_rewriter_t* rewriter,
                                                   loom_op_t* op) {
  const loom_module_t* module = rewriter->module;
  loom_metal_mma_builder_t b = {
      .builder = &rewriter->builder,
      .location = op->location,
  };
  loom_builder_set_before(b.builder, op);
  const loom_type_t f16 = loom_type_scalar(LOOM_SCALAR_TYPE_F16);
  const loom_type_t f32 = loom_type_scalar(LOOM_SCALAR_TYPE_F32);
  const loom_type_t f16x2 =
      loom_type_shaped_1d(LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_F16, 2, 0);
  const loom_type_t f16x4 =
      loom_type_shaped_1d(LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_F16, 4, 0);
  const loom_type_t f32x2 =
      loom_type_shaped_1d(LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_F32, 2, 0);
  const loom_type_t f32x4 =
      loom_type_shaped_1d(LOOM_TYPE_VECTOR, LOOM_SCALAR_TYPE_F32, 4, 0);
  const loom_value_id_t init = loom_vector_mma_init(op);
  const loom_type_t result_type =
      loom_module_value_type(module, loom_vector_mma_result(op));

  loom_metal_wave32_mma_lanes_t lanes = {0};
  IREE_RETURN_IF_ERROR(loom_metal_mma_lanes(&b, &lanes));
  loom_value_id_t eight = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_mma_constant(&b, 8, &eight));

  loom_value_id_t lhs[LOOM_METAL_WAVE32_SOURCE_ELEMENTS];
  loom_value_id_t rhs[LOOM_METAL_WAVE32_SOURCE_ELEMENTS];
  for (int64_t k = 0; k < LOOM_METAL_WAVE32_SOURCE_ELEMENTS; ++k) {
    IREE_RETURN_IF_ERROR(
        loom_metal_mma_extract(&b, loom_vector_mma_lhs(op), k, f16, &lhs[k]));
    IREE_RETURN_IF_ERROR(
        loom_metal_mma_extract(&b, loom_vector_mma_rhs(op), k, f16, &rhs[k]));
  }

  // lhs tile (h, s): the lane needs K = 8s + 2q and 8s + 2q + 1 of its native
  // row's wave32 row in half h. In round u every lane offers K = 2u, 2u + 1,
  // 8 + 2u and 8 + 2u + 1, covering both K steps.
  loom_value_id_t lhs_holder[4];
  for (int64_t u = 0; u < 4; ++u) {
    const loom_value_id_t values[4] = {lhs[2 * u], lhs[2 * u + 1],
                                       lhs[8 + 2 * u], lhs[8 + 2 * u + 1]};
    IREE_RETURN_IF_ERROR(
        loom_metal_mma_pack(&b, values, 4, f16x4, &lhs_holder[u]));
  }
  loom_value_id_t lhs_tiles[2][2];
  for (int64_t h = 0; h < 2; ++h) {
    loom_value_id_t rounds[4];
    for (int64_t u = 0; u < 4; ++u) {
      IREE_RETURN_IF_ERROR(loom_metal_mma_shuffle(
          &b, lhs_holder[u], lanes.lhs_source[h], f16x4, &rounds[u]));
    }
    loom_value_id_t row = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(
        loom_metal_mma_select4(&b, lanes.column_pair, rounds, f16x4, &row));
    for (int64_t s = 0; s < 2; ++s) {
      loom_value_id_t pair[2];
      for (int64_t e = 0; e < 2; ++e) {
        IREE_RETURN_IF_ERROR(
            loom_metal_mma_extract(&b, row, 2 * s + e, f16, &pair[e]));
      }
      loom_value_id_t tile = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_metal_mma_pack(&b, pair, 2, f16x2, &tile));
      IREE_RETURN_IF_ERROR(loom_metal_mma_fragment(
          &b, LOOM_VECTOR_ROLE_LHS, tile, eight, f16x2, &lhs_tiles[h][s]));
    }
  }

  // rhs tile (h, s, j): the lane needs K = 8s + r of columns 8j + 2q + e of
  // half h, with native row r = round + 4*(lane/16). In round t every lane
  // offers K = t, 4 + t, 8 + t and 12 + t.
  loom_value_id_t rhs_holder[4];
  for (int64_t t = 0; t < 4; ++t) {
    const loom_value_id_t values[4] = {rhs[t], rhs[4 + t], rhs[8 + t],
                                       rhs[12 + t]};
    IREE_RETURN_IF_ERROR(
        loom_metal_mma_pack(&b, values, 4, f16x4, &rhs_holder[t]));
  }
  loom_value_id_t rhs_tiles[2][2][2];
  for (int64_t h = 0; h < 2; ++h) {
    for (int64_t j = 0; j < 2; ++j) {
      loom_value_id_t columns[2][2];
      for (int64_t e = 0; e < 2; ++e) {
        loom_value_id_t rounds[4];
        for (int64_t t = 0; t < 4; ++t) {
          IREE_RETURN_IF_ERROR(loom_metal_mma_shuffle(
              &b, rhs_holder[t], lanes.column_source[h][j][e], f16x4,
              &rounds[t]));
        }
        loom_value_id_t column = LOOM_VALUE_ID_INVALID;
        IREE_RETURN_IF_ERROR(loom_metal_mma_select4(&b, lanes.row_round, rounds,
                                                    f16x4, &column));
        loom_value_id_t elements[4];
        for (int64_t v = 0; v < 4; ++v) {
          IREE_RETURN_IF_ERROR(
              loom_metal_mma_extract(&b, column, v, f16, &elements[v]));
        }
        for (int64_t s = 0; s < 2; ++s) {
          IREE_RETURN_IF_ERROR(loom_metal_mma_half_element(
              &b, &lanes, elements, 2 * s, 1, f16, &columns[s][e]));
        }
      }
      for (int64_t s = 0; s < 2; ++s) {
        loom_value_id_t tile = LOOM_VALUE_ID_INVALID;
        IREE_RETURN_IF_ERROR(
            loom_metal_mma_pack(&b, columns[s], 2, f16x2, &tile));
        IREE_RETURN_IF_ERROR(loom_metal_mma_fragment(
            &b, LOOM_VECTOR_ROLE_RHS, tile, eight, f16x2, &rhs_tiles[h][s][j]));
      }
    }
  }

  // Accumulator tile (h, j): the lane needs columns 8j + 2q + e of half h at
  // wave32 element (r + 4h) % 8 = round + 4*((lane/16) xor h). In round t
  // every lane offers elements t and 4 + t.
  loom_value_id_t init_tiles[2][2];
  if (loom_metal_mma_init_is_splat(module, init)) {
    loom_value_id_t scalar = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_mma_extract(&b, init, 0, f32, &scalar));
    const loom_value_id_t pair[2] = {scalar, scalar};
    loom_value_id_t tile = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_mma_pack(&b, pair, 2, f32x2, &tile));
    for (int64_t h = 0; h < 2; ++h) {
      for (int64_t j = 0; j < 2; ++j) {
        IREE_RETURN_IF_ERROR(loom_metal_mma_fragment(
            &b, LOOM_VECTOR_ROLE_INIT, tile, eight, f32x2, &init_tiles[h][j]));
      }
    }
  } else {
    loom_value_id_t init_holder[4];
    for (int64_t t = 0; t < 4; ++t) {
      loom_value_id_t pair[2];
      IREE_RETURN_IF_ERROR(loom_metal_mma_extract(&b, init, t, f32, &pair[0]));
      IREE_RETURN_IF_ERROR(
          loom_metal_mma_extract(&b, init, 4 + t, f32, &pair[1]));
      IREE_RETURN_IF_ERROR(
          loom_metal_mma_pack(&b, pair, 2, f32x2, &init_holder[t]));
    }
    for (int64_t h = 0; h < 2; ++h) {
      for (int64_t j = 0; j < 2; ++j) {
        loom_value_id_t pair[2];
        for (int64_t e = 0; e < 2; ++e) {
          loom_value_id_t rounds[4];
          for (int64_t t = 0; t < 4; ++t) {
            IREE_RETURN_IF_ERROR(loom_metal_mma_shuffle(
                &b, init_holder[t], lanes.column_source[h][j][e], f32x2,
                &rounds[t]));
          }
          loom_value_id_t column = LOOM_VALUE_ID_INVALID;
          IREE_RETURN_IF_ERROR(loom_metal_mma_select4(
              &b, lanes.row_round, rounds, f32x2, &column));
          loom_value_id_t elements[2];
          for (int64_t v = 0; v < 2; ++v) {
            IREE_RETURN_IF_ERROR(
                loom_metal_mma_extract(&b, column, v, f32, &elements[v]));
          }
          IREE_RETURN_IF_ERROR(loom_metal_mma_select(
              &b, lanes.low_half, elements[h], elements[1 - h], f32,
              &pair[e]));
        }
        loom_value_id_t tile = LOOM_VALUE_ID_INVALID;
        IREE_RETURN_IF_ERROR(loom_metal_mma_pack(&b, pair, 2, f32x2, &tile));
        IREE_RETURN_IF_ERROR(loom_metal_mma_fragment(
            &b, LOOM_VECTOR_ROLE_INIT, tile, eight, f32x2, &init_tiles[h][j]));
      }
    }
  }

  // Two native steps per output tile, in increasing K.
  loom_value_id_t result_tiles[2][2];
  for (int64_t h = 0; h < 2; ++h) {
    for (int64_t j = 0; j < 2; ++j) {
      loom_value_id_t accumulator = init_tiles[h][j];
      for (int64_t s = 0; s < 2; ++s) {
        loom_op_t* mma = NULL;
        IREE_RETURN_IF_ERROR(loom_vector_mma_build(
            b.builder, 0, lhs_tiles[h][s], rhs_tiles[h][s][j], accumulator,
            f32x2, b.location, &mma));
        accumulator = loom_vector_mma_result(mma);
      }
      result_tiles[h][j] = accumulator;
    }
  }

  // Wave32 result element r of lane L is tile (L/16, (L/8)%2) at native
  // element L%2 of lane result_source[r]. Elements r < 4 of half p come from
  // native half p and elements r >= 4 from native half 1 - p, so a native
  // lane offers tile h = (lane/16) xor (r/4); each holder carries both column
  // tiles.
  loom_value_id_t tile_holder[2];
  for (int64_t h = 0; h < 2; ++h) {
    loom_value_id_t values[4];
    for (int64_t j = 0; j < 2; ++j) {
      for (int64_t e = 0; e < 2; ++e) {
        IREE_RETURN_IF_ERROR(loom_metal_mma_extract(&b, result_tiles[h][j], e,
                                                    f32, &values[2 * j + e]));
      }
    }
    IREE_RETURN_IF_ERROR(
        loom_metal_mma_pack(&b, values, 4, f32x4, &tile_holder[h]));
  }
  loom_value_id_t result_holder[2];
  for (int64_t block = 0; block < 2; ++block) {
    IREE_RETURN_IF_ERROR(loom_metal_mma_select(
        &b, lanes.low_half, tile_holder[block], tile_holder[1 - block], f32x4,
        &result_holder[block]));
  }
  loom_value_id_t result[LOOM_METAL_WAVE32_RESULT_ELEMENTS];
  for (int64_t element = 0; element < LOOM_METAL_WAVE32_RESULT_ELEMENTS;
       ++element) {
    loom_value_id_t row = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(
        loom_metal_mma_shuffle(&b, result_holder[element / 4],
                               lanes.result_source[element], f32x4, &row));
    loom_value_id_t values[4];
    for (int64_t v = 0; v < 4; ++v) {
      IREE_RETURN_IF_ERROR(loom_metal_mma_extract(&b, row, v, f32, &values[v]));
    }
    loom_value_id_t low = LOOM_VALUE_ID_INVALID;
    loom_value_id_t high = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(
        loom_metal_mma_select(&b, lanes.even, values[0], values[1], f32, &low));
    IREE_RETURN_IF_ERROR(loom_metal_mma_select(&b, lanes.even, values[2],
                                               values[3], f32, &high));
    IREE_RETURN_IF_ERROR(loom_metal_mma_select(&b, lanes.high_column_tile, high,
                                               low, f32, &result[element]));
  }
  loom_value_id_t payload = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_mma_pack(
      &b, result, LOOM_METAL_WAVE32_RESULT_ELEMENTS, result_type, &payload));
  // The result stays a wave32 accumulator fragment, so later products that
  // accumulate into it through loop-carried or branch values keep their
  // fragment facts. A result-only role would vanish where it meets an init
  // fragment at a loop entry.
  loom_value_id_t sixteen = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_metal_mma_constant(&b, LOOM_METAL_WAVE32_TILE, &sixteen));
  loom_value_id_t replacement = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_mma_fragment(
      &b, LOOM_VECTOR_ROLE_INIT, payload, sixteen, result_type, &replacement));
  return loom_rewriter_replace_all_uses_and_erase(rewriter, op, &replacement,
                                                  1);
}

iree_status_t loom_metal_legalize_wave32_mma(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  if (context->mode != LOOM_TARGET_LEGALIZATION_MODE_FINAL ||
      !loom_metal_matrix_is_wave32_mma(context->module, context->fact_table,
                                       op)) {
    *out_result = (loom_target_legalizer_result_t){
        .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
    };
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_metal_rewrite_wave32_mma(context->rewriter, op));
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN,
  };
  return iree_ok_status();
}

iree_status_t loom_metal_legalize_wave32_fragment_memory(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  if (loom_vector_fragment_isa(op)) {
    return loom_metal_forward_fragment_data(context, op, out_result);
  }
  // Expanding fragment memory early would expose static component accesses
  // to vector-bank scalar replacement, which splits accumulator banks and
  // drops the fragment facts vector.mma needs.
  if (context->mode != LOOM_TARGET_LEGALIZATION_MODE_FINAL) {
    *out_result = (loom_target_legalizer_result_t){
        .action = LOOM_TARGET_LEGALIZER_ACTION_DEFER,
    };
    return iree_ok_status();
  }
  bool rewritten = false;
  if (loom_vector_fragment_load_isa(op)) {
    IREE_RETURN_IF_ERROR(
        loom_metal_rewrite_fragment_load(context->rewriter, op, &rewritten));
  } else if (loom_vector_fragment_store_isa(op)) {
    IREE_RETURN_IF_ERROR(
        loom_metal_rewrite_fragment_store(context->rewriter, op, &rewritten));
  }
  *out_result = (loom_target_legalizer_result_t){
      .action = rewritten ? LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN
                          : LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  return iree_ok_status();
}
