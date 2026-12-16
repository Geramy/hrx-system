// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/lower/global.h"

#include "loom/codegen/low/builder.h"
#include "loom/codegen/low/lower/bindings.h"
#include "loom/ir/module.h"
#include "loom/ops/global/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/metal/descriptors/descriptors.h"
#include "loom/target/arch/metal/records/target_records.h"

static iree_status_t loom_metal_select_rt_intersect_ray(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t* out_plan) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_value_id_t* results = loom_op_const_results(source_op);
  for (uint16_t i = 0; i < source_op->result_count; ++i) {
    loom_type_t low_type = loom_type_none();
    IREE_RETURN_IF_ERROR(loom_low_lower_make_typed_register_type(
        context, METAL_AIR_CORE_REG_CLASS_ID_VALUE, 1,
        loom_module_value_type(module, results[i]), &low_type));
    IREE_RETURN_IF_ERROR(
        loom_low_lower_plan_value_type(context, results[i], low_type));
  }
  *out_plan = loom_low_lower_plan_make(source_op->kind, NULL);
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_rt_intersect_ray(
    loom_low_lower_context_t* context, const loom_op_t* source_op) {
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_lower_context_descriptor_set(context);

  const loom_value_id_t operands[6] = {
      loom_low_lower_lookup_value(
          context, loom_kernel_rt_intersect_ray_accel(source_op)),
      loom_low_lower_lookup_value(
          context, loom_kernel_rt_intersect_ray_ray_origin(source_op)),
      loom_low_lower_lookup_value(
          context, loom_kernel_rt_intersect_ray_ray_dir(source_op)),
      loom_low_lower_lookup_value(
          context, loom_kernel_rt_intersect_ray_ray_tmin(source_op)),
      loom_low_lower_lookup_value(
          context, loom_kernel_rt_intersect_ray_ray_tmax(source_op)),
      loom_low_lower_lookup_value(
          context, loom_kernel_rt_intersect_ray_instance_mask(source_op)),
  };

  const loom_value_id_t* source_results = loom_op_const_results(source_op);
  loom_type_t result_types[5];
  for (uint32_t i = 0; i < 5; ++i) {
    result_types[i] =
        loom_low_lower_value_binding_type(context, source_results[i]);
  }

  int64_t accel_kind_imm = 0;  // 0 = instance (TLAS), 1 = primitive (BLAS)
  if (loom_kernel_rt_intersect_ray_has_accel_kind(source_op) &&
      loom_kernel_rt_intersect_ray_accel_kind(source_op) ==
          LOOM_KERNEL_RT_INTERSECT_RAY_ACCEL_KIND_PRIMITIVE) {
    accel_kind_imm = 1;
  }
  int64_t any_hit_imm = 0;
  if (loom_kernel_rt_intersect_ray_has_any_hit(source_op) &&
      loom_kernel_rt_intersect_ray_any_hit(source_op)) {
    any_hit_imm = 1;
  }

  loom_string_id_t accel_kind_name = LOOM_STRING_ID_INVALID;
  loom_string_id_t any_hit_name = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_builder_intern_string(
      builder, IREE_SV("accel_kind"), &accel_kind_name));
  IREE_RETURN_IF_ERROR(
      loom_builder_intern_string(builder, IREE_SV("any_hit"), &any_hit_name));
  const loom_named_attr_t attrs[2] = {
      {.name_id = accel_kind_name, .value = loom_attr_i64(accel_kind_imm)},
      {.name_id = any_hit_name, .value = loom_attr_i64(any_hit_imm)},
  };

  const loom_low_descriptor_t* descriptor =
      loom_low_descriptor_set_descriptor_at(
          descriptor_set, METAL_AIR_CORE_DESCRIPTOR_REF_RT_INTERSECT_RAY);
  loom_op_t* low_op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
      builder, descriptor_set, descriptor, /*access_flags=*/0, operands,
      IREE_ARRAYSIZE(operands),
      loom_make_named_attr_slice(attrs, IREE_ARRAYSIZE(attrs)), result_types,
      IREE_ARRAYSIZE(result_types), /*tied_results=*/NULL,
      /*tied_result_count=*/0, source_op->location, &low_op));
  const loom_value_slice_t low_results = loom_low_op_results(low_op);
  for (uint32_t i = 0; i < 5; ++i) {
    IREE_RETURN_IF_ERROR(loom_low_lower_bind_value(
        context, source_results[i], loom_value_slice_get(low_results, i)));
  }
  return iree_ok_status();
}

iree_status_t loom_metal_select_op(void* user_data,
                                   loom_low_lower_context_t* context,
                                   const loom_op_t* source_op,
                                   loom_low_lower_plan_t* out_plan) {
  (void)user_data;
  *out_plan = loom_low_lower_plan_empty();
  if (source_op->kind == LOOM_OP_KERNEL_RT_INTERSECT_RAY) {
    return loom_metal_select_rt_intersect_ray(context, source_op, out_plan);
  }
  if (source_op->kind != LOOM_OP_GLOBAL_LOAD) {
    return iree_ok_status();
  }
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_symbol_ref_t symbol = loom_global_load_global(source_op);
  if (loom_symbol_implements(&module->symbols.entries[symbol.symbol_id],
                             LOOM_SYMBOL_INTERFACE_RODATA)) {
    loom_type_t address_type = loom_type_none();
    IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
        context, METAL_AIR_CORE_REG_CLASS_ID_PTR_DEVICE, 1, &address_type));
    IREE_RETURN_IF_ERROR(loom_low_lower_plan_value_type(
        context, loom_global_load_result(source_op).values[0], address_type));
    *out_plan = loom_low_lower_plan_make(source_op->kind, NULL);
  }
  return iree_ok_status();
}

iree_status_t loom_metal_emit_op(void* user_data,
                                 loom_low_lower_context_t* context,
                                 const loom_op_t* source_op,
                                 loom_low_lower_plan_t plan) {
  (void)user_data;
  (void)plan;
  if (source_op->kind == LOOM_OP_KERNEL_RT_INTERSECT_RAY) {
    return loom_metal_emit_rt_intersect_ray(context, source_op);
  }
  IREE_ASSERT_EQ(source_op->kind, LOOM_OP_GLOBAL_LOAD);
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  const loom_low_descriptor_set_t* descriptor_set =
      loom_low_lower_context_descriptor_set(context);
  const loom_value_id_t result = loom_global_load_result(source_op).values[0];
  loom_type_t address_type = loom_low_lower_value_binding_type(context, result);
  loom_string_id_t symbol_name_id = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_builder_intern_string(builder, IREE_SV("symbol"), &symbol_name_id));
  loom_named_attr_t attribute = {
      .name_id = symbol_name_id,
      .value = loom_attr_symbol(loom_global_load_global(source_op)),
  };
  const loom_low_descriptor_t* descriptor =
      loom_low_descriptor_set_descriptor_at(
          descriptor_set, METAL_AIR_CORE_DESCRIPTOR_REF_GLOBAL_ADDRESS);
  loom_op_t* address = NULL;
  IREE_RETURN_IF_ERROR(loom_low_build_resolved_descriptor_op(
      builder, descriptor_set, descriptor, /*access_flags=*/0,
      /*operands=*/NULL, /*operand_count=*/0,
      loom_make_named_attr_slice(&attribute, 1), &address_type,
      /*result_count=*/1, /*tied_results=*/NULL, /*tied_result_count=*/0,
      source_op->location, &address));
  return loom_low_lower_bind_value(
      context, result, loom_value_slice_get(loom_low_op_results(address), 0));
}
