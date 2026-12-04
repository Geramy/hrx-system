// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/low_verify.h"

#include "iree/base/internal/arena.h"
#include "loom/codegen/low/diagnostics.h"
#include "loom/error/error_catalog.h"
#include "loom/error/parameter.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/metal/descriptors/descriptors.h"
#include "loom/target/registers.h"

typedef struct loom_metal_low_verify_state_t {
  // Module being verified.
  const loom_module_t* module;
  // Resolved low target for this function.
  const loom_low_resolved_target_t* target;
  // Borrowed function symbol name for diagnostics.
  iree_string_view_t function_name;
} loom_metal_low_verify_state_t;

static bool loom_metal_low_type_is_value(loom_type_t type) {
  return loom_low_type_is_register(type) &&
         loom_low_register_type_descriptor_set_stable_id(type) ==
             METAL_AIR_CORE_DESCRIPTOR_SET_ID &&
         loom_low_register_type_class_id(type) ==
             METAL_AIR_CORE_REG_CLASS_ID_VALUE &&
         loom_low_register_type_unit_count(type) == 1;
}

static iree_status_t loom_metal_low_emit_condition_mismatch(
    loom_low_verify_context_t* context, loom_metal_low_verify_state_t* state,
    const loom_op_t* op, loom_type_t actual_type) {
  const loom_diagnostic_param_t params[] = {
      loom_param_string(loom_low_diagnostic_target_key(state->target)),
      loom_param_string(loom_low_diagnostic_export_name(state->target)),
      loom_param_string(loom_low_diagnostic_config_key(state->target)),
      loom_param_string(state->function_name),
      loom_param_string(loom_op_name(state->module, op)),
      loom_param_type(actual_type),
      loom_param_string(IREE_SV("reg<metal.value : i1>")),
  };
  return loom_low_verify_context_emit(context, op, LOOM_ERR_TARGET_035, params,
                                      IREE_ARRAYSIZE(params));
}

static iree_status_t loom_metal_low_verify_condition(
    loom_low_verify_context_t* context, loom_metal_low_verify_state_t* state,
    const loom_op_t* op, loom_value_id_t condition) {
  const loom_type_t condition_type =
      loom_module_value_type(state->module, condition);
  if (loom_metal_low_type_is_value(condition_type)) {
    return iree_ok_status();
  }
  return loom_metal_low_emit_condition_mismatch(context, state, op,
                                                condition_type);
}

static iree_status_t loom_metal_low_begin_function(
    const loom_low_verify_provider_t* provider,
    loom_low_verify_context_t* context, void** out_provider_state) {
  (void)provider;
  *out_provider_state = NULL;
  loom_metal_low_verify_state_t* state = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      loom_low_verify_context_arena(context), sizeof(*state), (void**)&state));
  *state = (loom_metal_low_verify_state_t){
      .module = loom_low_verify_context_module(context),
      .target = loom_low_verify_context_target(context),
      .function_name = loom_low_diagnostic_function_name(
          loom_low_verify_context_module(context),
          loom_low_verify_context_function_op(context)),
  };
  *out_provider_state = state;
  return iree_ok_status();
}

static iree_status_t loom_metal_low_verify_op(
    const loom_low_verify_provider_t* provider,
    loom_low_verify_context_t* context, void* provider_state,
    const loom_low_descriptor_packet_t* packet) {
  (void)provider;
  loom_metal_low_verify_state_t* state =
      (loom_metal_low_verify_state_t*)provider_state;
  if (loom_low_verify_context_should_stop(context)) {
    return iree_ok_status();
  }
  const loom_op_t* op = packet->op;
  if (loom_low_scf_if_isa(op)) {
    return loom_metal_low_verify_condition(context, state, op,
                                           loom_low_scf_if_condition(op));
  }
  if (loom_low_scf_condition_isa(op)) {
    return loom_metal_low_verify_condition(
        context, state, op, loom_low_scf_condition_condition(op));
  }
  if (loom_low_cond_br_isa(op)) {
    return loom_metal_low_verify_condition(context, state, op,
                                           loom_low_cond_br_condition(op));
  }
  if (loom_low_func_exit_isa(op)) {
    return loom_metal_low_verify_condition(context, state, op,
                                           loom_low_func_exit_condition(op));
  }
  return iree_ok_status();
}

const loom_low_verify_provider_t loom_metal_low_verify_provider = {
    .name = IREE_SVL("metal"),
    .scope = {.descriptor_set_stable_id = METAL_AIR_CORE_DESCRIPTOR_SET_ID},
    .begin_function = loom_metal_low_begin_function,
    .verify_op = loom_metal_low_verify_op,
};
