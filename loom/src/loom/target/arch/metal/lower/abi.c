// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/lower/abi.h"

#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/metal/descriptors/descriptors.h"
#include "loom/target/arch/metal/records/target_records.h"
#include "loom/target/types.h"

static iree_status_t loom_metal_make_hal_buffer_type(
    loom_low_lower_context_t* context, loom_type_t* out_type) {
  *out_type = loom_type_none();
  loom_string_id_t hal_buffer_id = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(loom_low_lower_context_module(context),
                                IREE_SV("hal.buffer"), &hal_buffer_id));
  *out_type = loom_type_dialect_opaque(hal_buffer_id);
  return iree_ok_status();
}

static uint32_t loom_metal_hal_binding_index(loom_low_lower_context_t* context,
                                             uint16_t source_argument_index) {
  uint16_t argument_count = 0;
  const loom_value_id_t* argument_ids = loom_func_like_arg_ids(
      loom_low_lower_context_source_function(context), &argument_count);
  uint32_t binding_index = 0;
  for (uint16_t i = 0; i < source_argument_index && i < argument_count; ++i) {
    if (loom_type_is_buffer(loom_module_value_type(
            loom_low_lower_context_module(context), argument_ids[i]))) {
      ++binding_index;
    }
  }
  return binding_index;
}

iree_status_t loom_metal_map_argument(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_function_op, uint16_t source_argument_index,
    loom_value_id_t source_argument_id,
    loom_low_lower_abi_argument_t* out_argument) {
  (void)user_data;
  loom_module_t* module = loom_low_lower_context_module(context);
  const loom_type_t source_type =
      loom_module_value_type(module, source_argument_id);
  const loom_target_bundle_t* bundle = loom_low_lower_context_bundle(context);
  if (bundle->export_plan->abi_kind == LOOM_TARGET_ABI_HAL_KERNEL &&
      loom_type_is_buffer(source_type)) {
    loom_type_t binding_type = loom_type_none();
    IREE_RETURN_IF_ERROR(loom_low_lower_make_register_type(
        context, METAL_AIR_CORE_REG_CLASS_ID_PTR_DEVICE, 1, &binding_type));
    loom_type_t resource_source_type = loom_type_none();
    IREE_RETURN_IF_ERROR(
        loom_metal_make_hal_buffer_type(context, &resource_source_type));
    *out_argument = (loom_low_lower_abi_argument_t){
        .kind = LOOM_LOW_LOWER_ABI_ARGUMENT_RESOURCE,
        .abi_type = binding_type,
        .resource_import_kind = LOOM_LOW_RESOURCE_IMPORT_KIND_HAL_BINDING,
        .resource_index =
            loom_metal_hal_binding_index(context, source_argument_index),
        .resource_source_type = resource_source_type,
    };
    return iree_ok_status();
  }
  *out_argument = (loom_low_lower_abi_argument_t){
      .kind = LOOM_LOW_LOWER_ABI_ARGUMENT_DIRECT,
      .abi_type = loom_type_none(),
      .body_type = loom_type_none(),
  };
  // Index slots follow the argument's selected carrier; HAL reflection records
  // the slot width for parameter packing. A callee's buffer and view
  // parameters take the address space their argument facts prove, as values
  // do, so a private or workgroup buffer reaches a matching pointer.
  return loom_low_lower_map_value(context, source_function_op,
                                  source_argument_id, &out_argument->abi_type);
}

iree_status_t loom_metal_map_abi_layout(
    void* user_data, loom_low_lower_context_t* context,
    loom_low_lower_abi_layout_kind_t layout_kind, const loom_type_t* arg_types,
    iree_host_size_t arg_count, const loom_type_t* result_types,
    iree_host_size_t result_count, iree_arena_allocator_t* scratch_arena,
    loom_named_attr_slice_t* out_abi_layout) {
  (void)user_data;
  (void)arg_types;
  (void)result_types;
  *out_abi_layout = loom_named_attr_slice_empty();
  const loom_target_bundle_t* bundle = loom_low_lower_context_bundle(context);
  if (layout_kind != LOOM_LOW_LOWER_ABI_LAYOUT_KIND_KERNEL ||
      bundle->export_plan->abi_kind != LOOM_TARGET_ABI_HAL_KERNEL) {
    return iree_ok_status();
  }
  IREE_ASSERT_EQ(result_count, 0,
                 "Metal HAL ABI layout reached a kernel with results");

  uint16_t parameter_count = 0;
  const loom_low_lower_abi_argument_t* argument_map =
      loom_low_lower_context_argument_map(context, &parameter_count);
  uint16_t source_argument_count = 0;
  const loom_value_id_t* source_arguments = loom_func_like_arg_ids(
      loom_low_lower_context_source_function(context), &source_argument_count);
  IREE_ASSERT_EQ(source_argument_count, parameter_count,
                 "Metal HAL ABI layout reached an inconsistent argument map");

  loom_type_t* parameter_types = NULL;
  if (parameter_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        scratch_arena, parameter_count, sizeof(*parameter_types),
        (void**)&parameter_types));
  }
  iree_host_size_t direct_argument_count = 0;
  loom_module_t* module = loom_low_lower_context_module(context);
  // Bindings in signature order, each with the alignment the kernel states.
  int64_t* binding_alignments = NULL;
  uint16_t binding_count = 0;
  bool has_binding_alignment = false;
  if (parameter_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        &module->arena, parameter_count, sizeof(*binding_alignments),
        (void**)&binding_alignments));
  }
  for (uint16_t i = 0; i < parameter_count; ++i) {
    if (argument_map[i].kind == LOOM_LOW_LOWER_ABI_ARGUMENT_RESOURCE) {
      // The HAL interface receives bindings as buffers; the low carrier is the
      // device address read from the binding table.
      parameter_types[i] = loom_type_buffer();
      const uint64_t alignment =
          loom_low_lower_context_argument_alignment(context, i);
      binding_alignments[binding_count++] = (int64_t)alignment;
      has_binding_alignment |= alignment > 1;
    } else {
      parameter_types[i] = loom_module_value_type(module, source_arguments[i]);
      ++direct_argument_count;
    }
  }
  IREE_ASSERT_EQ(arg_count, direct_argument_count,
                 "Metal HAL ABI layout reached an inconsistent low signature");
  (void)direct_argument_count;

  loom_type_t signature = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_module_intern_function_type(
      module, parameter_types, parameter_count, NULL, 0, &signature));
  loom_string_id_t signature_key = LOOM_STRING_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(module, IREE_SV("signature"), &signature_key));
  loom_named_attr_t* fields = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(scratch_arena, 2,
                                                 sizeof(*fields),
                                                 (void**)&fields));
  uint16_t field_count = 0;
  if (has_binding_alignment) {
    // The emitter publishes these so the runtime rejects a dispatch whose
    // binding address breaks the kernel's stated precondition.
    loom_string_id_t alignments_key = LOOM_STRING_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_module_intern_string(
        module, IREE_SV("binding_alignments"), &alignments_key));
    fields[field_count++] = (loom_named_attr_t){
        .name_id = alignments_key,
        .value = loom_attr_i64_array(binding_alignments, binding_count),
    };
  }
  fields[field_count++] = (loom_named_attr_t){
      .name_id = signature_key,
      .value = loom_attr_type(loom_module_lookup_type_id(module, signature)),
  };
  *out_abi_layout = loom_make_named_attr_slice(fields, field_count);
  return iree_ok_status();
}
