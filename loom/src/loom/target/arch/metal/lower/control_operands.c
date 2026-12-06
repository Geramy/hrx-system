// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/lower/control_operands.h"

#include "loom/codegen/low/builder.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/metal/descriptors/descriptors.h"
#include "loom/target/arch/metal/lower/index.h"
#include "loom/target/registers.h"

// Returns the null-pointer descriptor of the address space |type| addresses,
// or UINT16_MAX when |type| is not a pointer register.
static uint16_t loom_metal_null_descriptor_ref(loom_type_t type) {
  if (!loom_low_type_is_register(type)) {
    return UINT16_MAX;
  }
  switch (loom_low_register_type_class_id(type)) {
    case METAL_AIR_CORE_REG_CLASS_ID_PTR_DEVICE:
      return METAL_AIR_CORE_DESCRIPTOR_REF_NULL_DEVICE;
    case METAL_AIR_CORE_REG_CLASS_ID_PTR_THREADGROUP:
      return METAL_AIR_CORE_DESCRIPTOR_REF_NULL_THREADGROUP;
    case METAL_AIR_CORE_REG_CLASS_ID_PTR_THREAD:
      return METAL_AIR_CORE_DESCRIPTOR_REF_NULL_THREAD;
    default:
      return UINT16_MAX;
  }
}

static bool loom_metal_buffer_is_null(loom_low_lower_context_t* context,
                                      loom_value_id_t source_value) {
  const loom_value_fact_table_t* facts =
      loom_low_lower_context_fact_table(context);
  loom_value_fact_buffer_reference_t reference = {0};
  return facts != NULL &&
         loom_value_facts_query_buffer_reference(
             &facts->context, loom_value_fact_table_lookup(facts, source_value),
             &reference) &&
         reference.nullability == LOOM_VALUE_FACT_REFERENCE_NULLABILITY_NULL;
}

// Returns the element of a scalar or 1-lane vector type, or false otherwise.
static bool loom_metal_singleton_element(loom_type_t type,
                                         loom_scalar_type_t* out_element) {
  if (loom_type_is_scalar(type) ||
      (loom_type_is_vector(type) && loom_type_rank(type) == 1 &&
       loom_type_is_all_static(type) && loom_type_dim(type, 0) == 1)) {
    *out_element = loom_type_element_type(type);
    return true;
  }
  return false;
}

// A scalar and a 1-lane vector of the same element share one AIR value (the
// AIR writer spells vector<1xT> as T), so a singleton alias that forwards a
// scalar register as a 1-lane vector only changes its Low type at a block edge.
static bool loom_metal_value_carriers_match(loom_type_t actual_type,
                                            loom_type_t required_type) {
  if (!loom_low_type_is_register(actual_type) ||
      !loom_low_type_is_register(required_type) ||
      loom_low_register_type_class_id(actual_type) !=
          METAL_AIR_CORE_REG_CLASS_ID_VALUE ||
      loom_low_register_type_class_id(required_type) !=
          METAL_AIR_CORE_REG_CLASS_ID_VALUE ||
      !loom_type_register_has_value_type(actual_type) ||
      !loom_type_register_has_value_type(required_type)) {
    return false;
  }
  loom_scalar_type_t actual_element;
  loom_scalar_type_t required_element;
  return loom_metal_singleton_element(*loom_type_register_value_type(actual_type),
                                      &actual_element) &&
         loom_metal_singleton_element(
             *loom_type_register_value_type(required_type), &required_element) &&
         actual_element == required_element;
}

iree_status_t loom_metal_prepare_control_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_terminator, loom_value_id_t source_value,
    loom_type_t actual_type, loom_type_t required_type, const void** out_plan) {
  *out_plan = NULL;
  const loom_type_t source_type = loom_module_value_type(
      loom_low_lower_context_module(context), source_value);
  if (loom_type_equal(source_type, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX))) {
    return loom_metal_index_prepare_control_operand(
        user_data, context, source_terminator, source_value, actual_type,
        required_type, out_plan);
  }
  if (loom_type_is_buffer(source_type) &&
      loom_metal_null_descriptor_ref(required_type) != UINT16_MAX &&
      loom_metal_buffer_is_null(context, source_value)) {
    // Null is rematerialized in the receiver's address space, not moved.
    static const uint8_t kNullBufferRecipe = 0;
    *out_plan = &kNullBufferRecipe;
    return iree_ok_status();
  }
  if (loom_metal_value_carriers_match(actual_type, required_type)) {
    // Retyped by loom_metal_emit_control_operand (NULL plan).
    return iree_ok_status();
  }
  return loom_low_lower_emit_source_type_unsupported(
      context, source_terminator, IREE_SV("operand"), source_type);
}

static iree_status_t loom_metal_build_control_conversion(
    loom_low_lower_context_t* context, const loom_op_t* source_terminator,
    uint16_t descriptor_ref, const loom_value_id_t* operands,
    iree_host_size_t operand_count, loom_type_t result_type,
    loom_value_id_t* out_low_value_id) {
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_lower_context_descriptor_set(context);
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
      loom_low_lower_context_builder(context), descriptor_set,
      loom_low_descriptor_set_descriptor_at(descriptor_set, descriptor_ref),
      /*access_flags=*/0, operands, operand_count,
      loom_named_attr_slice_empty(), &result_type, /*result_count=*/1,
      /*tied_results=*/NULL, /*tied_result_count=*/0,
      source_terminator->location, &op));
  *out_low_value_id = loom_value_slice_get(loom_low_op_results(op), 0);
  return iree_ok_status();
}

iree_status_t loom_metal_emit_control_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_terminator, loom_value_id_t source_value_id,
    loom_value_id_t low_value_id, loom_type_t required_low_type,
    const void* plan, loom_value_id_t* out_low_value_id) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_type_t source_type =
      loom_module_value_type(module, source_value_id);
  if (loom_type_equal(source_type, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX))) {
    return loom_metal_index_emit_control_operand(
        user_data, context, source_terminator, source_value_id, low_value_id,
        required_low_type, plan, out_low_value_id);
  }
  if (loom_metal_value_carriers_match(
          loom_module_value_type(module, low_value_id), required_low_type)) {
    return loom_metal_build_control_conversion(
        context, source_terminator, METAL_AIR_CORE_DESCRIPTOR_REF_BITCAST,
        &low_value_id, /*operand_count=*/1, required_low_type,
        out_low_value_id);
  }
  *out_low_value_id = low_value_id;
  const uint16_t descriptor_ref =
      loom_metal_null_descriptor_ref(required_low_type);
  if (plan == NULL || descriptor_ref == UINT16_MAX) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "Metal control operand conversion was not "
                            "prepared");
  }
  return loom_metal_build_control_conversion(
      context, source_terminator, descriptor_ref, /*operands=*/NULL,
      /*operand_count=*/0, required_low_type, out_low_value_id);
}
