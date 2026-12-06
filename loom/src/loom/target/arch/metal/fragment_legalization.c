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
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"

#define LOOM_METAL_WAVE32_TILE 16
#define LOOM_METAL_WAVE32_SOURCE_ELEMENTS 16
#define LOOM_METAL_WAVE32_RESULT_ELEMENTS 8
// Elements of a 16x16 tensor-operation block held by one lane, as two rows of
// contiguous elements.
#define LOOM_METAL_TENSOR_BLOCK_ELEMENTS 8
#define LOOM_METAL_TENSOR_BLOCK_ROWS 2
#define LOOM_METAL_TENSOR_BLOCK_RUN 4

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

// Loads lane |lane|'s row of a 16x16 lhs tile from a row-major view: row
// origin + lane % 16, reduction origin through origin + 15.
static iree_status_t loom_metal_wave32_lhs_row_load(
    loom_builder_t* builder, const loom_metal_fragment_access_t* access,
    const loom_metal_wave32_lane_t* lane, loom_type_t result_type,
    loom_location_id_t location, loom_value_id_t* out_value) {
  loom_value_id_t indices[2] = {LOOM_VALUE_ID_INVALID, access->origin[1]};
  IREE_RETURN_IF_ERROR(loom_metal_index_add(builder, access->origin[0],
                                            lane->column, location,
                                            &indices[0]));
  const int64_t dynamic[2] = {INT64_MIN, INT64_MIN};
  loom_op_t* load = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_load_build(builder, 0, 0, access->view,
                                              indices, 2, dynamic, 2, 0, 0,
                                              result_type, location, &load));
  *out_value = loom_vector_load_result(load);
  return iree_ok_status();
}

// Loads the lane's |element_count| fragment elements one by one and gathers
// them into the wave32 payload.
static iree_status_t loom_metal_wave32_element_loads(
    loom_builder_t* builder, loom_vector_role_t role,
    const loom_metal_fragment_access_t* access,
    const loom_metal_wave32_lane_t* lane, uint64_t element_count,
    loom_scalar_type_t element_type, loom_type_t result_type,
    loom_location_id_t location, loom_value_id_t* out_value) {
  loom_value_id_t elements[LOOM_METAL_WAVE32_SOURCE_ELEMENTS];
  for (uint64_t e = 0; e < element_count; ++e) {
    loom_value_id_t indices[2];
    if (role == LOOM_VECTOR_ROLE_LHS) {
      // lhs[m, k]: row origin + lane % 16, reduction origin + e.
      IREE_RETURN_IF_ERROR(loom_metal_index_add(
          builder, access->origin[0], lane->column, location, &indices[0]));
      loom_value_id_t k = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(
          loom_metal_index_constant(builder, (int64_t)e, location, &k));
      IREE_RETURN_IF_ERROR(loom_metal_index_add(builder, access->origin[1], k,
                                                location, &indices[1]));
    } else if (role == LOOM_VECTOR_ROLE_RHS) {
      // rhs[k, n]: reduction origin + e, column origin + lane % 16.
      loom_value_id_t k = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(
          loom_metal_index_constant(builder, (int64_t)e, location, &k));
      IREE_RETURN_IF_ERROR(loom_metal_index_add(builder, access->origin[0], k,
                                                location, &indices[0]));
      IREE_RETURN_IF_ERROR(loom_metal_index_add(
          builder, access->origin[1], lane->column, location, &indices[1]));
    } else {
      IREE_RETURN_IF_ERROR(
          loom_metal_wave32_result_row(builder, access->origin[0], lane,
                                       (int64_t)e, location, &indices[0]));
      IREE_RETURN_IF_ERROR(loom_metal_index_add(
          builder, access->origin[1], lane->column, location, &indices[1]));
    }
    IREE_RETURN_IF_ERROR(loom_metal_view_load(builder, access->view, indices,
                                              loom_type_scalar(element_type),
                                              location, &elements[e]));
  }
  loom_op_t* payload = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_from_elements_build(
      builder, elements, element_count, result_type, location, &payload));
  *out_value = loom_vector_from_elements_result(payload);
  return iree_ok_status();
}

// Indices of the two runs of contiguous elements that a lane holds of a 16x16
// tensor-operation block. Lane L starts both at column 4*(L%2) + 8*((L/8)%2);
// the rows are ((L/2)%4) + 4*(L/16) and eight rows later.
static iree_status_t loom_metal_tensor_block_runs(
    loom_builder_t* builder, const loom_metal_fragment_access_t* access,
    loom_location_id_t location,
    loom_value_id_t out_indices[LOOM_METAL_TENSOR_BLOCK_ROWS][2]) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_kernel_subgroup_lane_id_build(
      builder, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX), location, &op));
  const loom_value_id_t lane = loom_kernel_subgroup_lane_id_result(op);
  // Each term is (lane / divisor) % modulus * scale.
  static const struct {
    uint8_t axis;
    uint8_t divisor;
    uint8_t modulus;
    uint8_t scale;
  } kTerms[] = {{0, 2, 4, 1}, {0, 16, 2, 4}, {1, 1, 2, 4}, {1, 8, 2, 8}};
  loom_value_id_t origin[2] = {access->origin[0], access->origin[1]};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kTerms); ++i) {
    loom_value_id_t divisor = LOOM_VALUE_ID_INVALID;
    loom_value_id_t modulus = LOOM_VALUE_ID_INVALID;
    loom_value_id_t scale = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_index_constant(builder, kTerms[i].divisor,
                                                   location, &divisor));
    IREE_RETURN_IF_ERROR(loom_metal_index_constant(builder, kTerms[i].modulus,
                                                   location, &modulus));
    IREE_RETURN_IF_ERROR(loom_metal_index_constant(builder, kTerms[i].scale,
                                                   location, &scale));
    IREE_RETURN_IF_ERROR(
        loom_index_div_build(builder, lane, divisor, location, &op));
    IREE_RETURN_IF_ERROR(loom_index_rem_build(
        builder, loom_index_div_result(op), modulus, location, &op));
    IREE_RETURN_IF_ERROR(loom_index_mul_build(
        builder, loom_index_rem_result(op), scale, location, &op));
    loom_value_id_t* axis_origin = &origin[kTerms[i].axis];
    IREE_RETURN_IF_ERROR(loom_metal_index_add(builder, *axis_origin,
                                              loom_index_mul_result(op),
                                              location, axis_origin));
  }
  loom_value_id_t eight = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_index_constant(
      builder, LOOM_METAL_WAVE32_TILE / 2, location, &eight));
  out_indices[0][0] = origin[0];
  out_indices[0][1] = origin[1];
  out_indices[1][1] = origin[1];
  return loom_metal_index_add(builder, origin[0], eight, location,
                              &out_indices[1][0]);
}

static loom_type_t loom_metal_tensor_block_run_type(
    loom_scalar_type_t element_type) {
  return loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, element_type,
      loom_dim_pack_static(LOOM_METAL_TENSOR_BLOCK_RUN), 0);
}

static iree_status_t loom_metal_tensor_block_load(
    loom_builder_t* builder, const loom_metal_fragment_access_t* access,
    loom_scalar_type_t element_type, loom_type_t result_type,
    loom_location_id_t location, loom_value_id_t* out_value) {
  loom_value_id_t indices[LOOM_METAL_TENSOR_BLOCK_ROWS][2];
  IREE_RETURN_IF_ERROR(
      loom_metal_tensor_block_runs(builder, access, location, indices));
  const int64_t dynamic[2] = {INT64_MIN, INT64_MIN};
  loom_value_id_t runs[LOOM_METAL_TENSOR_BLOCK_ROWS];
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(runs); ++i) {
    loom_op_t* load = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_load_build(
        builder, 0, 0, access->view, indices[i], 2, dynamic, 2, 0, 0,
        loom_metal_tensor_block_run_type(element_type), location, &load));
    runs[i] = loom_vector_load_result(load);
  }
  loom_op_t* concat = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_concat_build(
      builder, 0, runs, IREE_ARRAYSIZE(runs), result_type, location, &concat));
  *out_value = loom_vector_concat_result(concat);
  return iree_ok_status();
}

static iree_status_t loom_metal_tensor_block_store(
    loom_builder_t* builder, const loom_metal_fragment_access_t* access,
    loom_value_id_t value, loom_scalar_type_t element_type,
    loom_location_id_t location) {
  loom_value_id_t indices[LOOM_METAL_TENSOR_BLOCK_ROWS][2];
  IREE_RETURN_IF_ERROR(
      loom_metal_tensor_block_runs(builder, access, location, indices));
  const int64_t dynamic[2] = {INT64_MIN, INT64_MIN};
  for (int64_t i = 0; i < LOOM_METAL_TENSOR_BLOCK_ROWS; ++i) {
    loom_value_id_t elements[LOOM_METAL_TENSOR_BLOCK_RUN];
    for (int64_t e = 0; e < LOOM_METAL_TENSOR_BLOCK_RUN; ++e) {
      const int64_t position = i * LOOM_METAL_TENSOR_BLOCK_RUN + e;
      loom_op_t* extract = NULL;
      IREE_RETURN_IF_ERROR(loom_vector_extract_build(
          builder, value, NULL, 0, &position, 1,
          loom_type_scalar(element_type), location, &extract));
      elements[e] = loom_vector_extract_result(extract);
    }
    loom_op_t* run = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_from_elements_build(
        builder, elements, IREE_ARRAYSIZE(elements),
        loom_metal_tensor_block_run_type(element_type), location, &run));
    loom_op_t* store = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_store_build(
        builder, 0, 0, loom_vector_from_elements_result(run), access->view,
        indices[i], 2, dynamic, 2, 0, 0, location, &store));
  }
  return iree_ok_status();
}

// True when an lhs or rhs payload holds a lane's share of a 16x16
// tensor-operation block. Its runs are contiguous only in a row-major view.
static bool loom_metal_fragment_is_tensor_block(const loom_module_t* module,
                                                loom_vector_role_t role,
                                                loom_type_t payload_type,
                                                loom_value_id_t view) {
  return (role == LOOM_VECTOR_ROLE_LHS || role == LOOM_VECTOR_ROLE_RHS) &&
         loom_metal_is_wave32_payload(payload_type,
                                      LOOM_METAL_TENSOR_BLOCK_ELEMENTS) &&
         !loom_type_has_encoding(loom_module_value_type(module, view));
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
  const bool is_tensor_block = loom_metal_fragment_is_tensor_block(
      module, role, result_type, loom_vector_fragment_load_view(op));
  if (loom_vector_fragment_load_blocks_is_present(op) ||
      loom_vector_fragment_load_auxiliary(op).count != 0 ||
      !(is_tensor_block ||
        loom_metal_is_wave32_payload(result_type, element_count)) ||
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
  if (!is_tensor_block) {
    IREE_RETURN_IF_ERROR(loom_metal_wave32_lane(builder, location, &lane));
  }

  loom_value_id_t payload_value = LOOM_VALUE_ID_INVALID;
  if (is_tensor_block) {
    IREE_RETURN_IF_ERROR(
        loom_metal_tensor_block_load(builder, &access, element_type,
                                     result_type, location, &payload_value));
  } else if (role == LOOM_VECTOR_ROLE_LHS &&
      !loom_type_has_encoding(loom_module_value_type(module, view))) {
    // The lane's lhs row is contiguous in a row-major view: one vector load.
    IREE_RETURN_IF_ERROR(loom_metal_wave32_lhs_row_load(
        builder, &access, &lane, result_type, location, &payload_value));
  } else {
    IREE_RETURN_IF_ERROR(loom_metal_wave32_element_loads(
        builder, role, &access, &lane, element_count, element_type,
        result_type, location, &payload_value));
  }
  loom_op_t* fragment = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_fragment_build(
      builder, 0, role, payload_value, LOOM_VALUE_ID_INVALID,
      loom_vector_fragment_load_rows(op), loom_vector_fragment_load_columns(op),
      NULL, 0, NULL, 0, result_type, location, &fragment));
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
  const bool is_tensor_block = loom_metal_fragment_is_tensor_block(
      module, loom_vector_fragment_store_role(op), value_type,
      loom_vector_fragment_store_view(op));
  if ((loom_vector_fragment_store_role(op) != LOOM_VECTOR_ROLE_RESULT &&
       !is_tensor_block) ||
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
  const bool narrows =
      !is_tensor_block && element_type == LOOM_SCALAR_TYPE_F32 &&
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
  if (is_tensor_block) {
    IREE_RETURN_IF_ERROR(loom_metal_tensor_block_store(
        builder, &access, value, element_type, location));
    IREE_RETURN_IF_ERROR(loom_rewriter_erase(rewriter, op));
    *out_rewritten = true;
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

// A fragment whose users are only lane extracts is an identity on its data.
// Forwarding the data lets lane programs eliminate the wide payload, which has
// no AIR vector carrier. Fragments that reach a vector.mma, possibly through
// loop-carried values, keep their wrapper and its facts: target lowering
// executes the product on simdgroup_matrix and plans the fragment's
// realization from them.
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
