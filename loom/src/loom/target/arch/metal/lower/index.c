// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/lower/index.h"

#include "loom/codegen/low/descriptors.h"
#include "loom/codegen/low/lower/bindings.h"
#include "loom/codegen/low/lower/context.h"
#include "loom/codegen/low/lower/representation_observer.h"
#include "loom/ir/module.h"
#include "loom/ops/index/carrier.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/target/arch/metal/descriptors/descriptors.h"
#include "loom/target/registers.h"
#include "loom/util/fact_table.h"

//===----------------------------------------------------------------------===//
// Source value queries
//===----------------------------------------------------------------------===//

static bool loom_metal_index_is_index(const loom_module_t* module,
                                      loom_value_id_t value_id) {
  return loom_type_equal(loom_module_value_type(module, value_id),
                         loom_type_scalar(LOOM_SCALAR_TYPE_INDEX));
}

static loom_value_facts_t loom_metal_index_facts(
    const loom_low_lower_context_t* context, loom_value_id_t value_id) {
  return loom_value_fact_table_lookup(
      loom_low_lower_context_fact_table((loom_low_lower_context_t*)context),
      value_id);
}

static bool loom_metal_index_facts_fit_native(loom_value_facts_t facts) {
  return loom_value_facts_fit_signed_bit_count(facts, 32);
}

// Returns the carrier the facts of |value_id| establish: 64 when the value
// needs the wide carrier, 32 when it fits, and 0 when its envelope cannot tell.
static int32_t loom_metal_index_fact_bitwidth(loom_low_lower_context_t* context,
                                              loom_value_id_t value_id) {
  const loom_value_fact_table_t* fact_table =
      loom_low_lower_context_fact_table(context);
  return loom_index_value_fact_carrier_bitwidth(
      &fact_table->context, loom_low_lower_context_module(context), value_id,
      LOOM_SCALAR_TYPE_INDEX,
      loom_value_fact_table_lookup(fact_table, value_id));
}

static bool loom_metal_index_value_is_wide(loom_low_lower_context_t* context,
                                           loom_value_id_t value_id) {
  loom_low_representation_id_t representation = LOOM_LOW_REPRESENTATION_ID_NONE;
  loom_low_lower_representation_lookup_if_ready(context, value_id,
                                                &representation);
  return representation == LOOM_METAL_INDEX_REPRESENTATION_WIDE ||
         loom_metal_index_fact_bitwidth(context, value_id) == 64;
}

// Returns the index width held by a metal.value carrier, or 0 for any other
// register type.
static uint32_t loom_metal_index_carrier_bitwidth(loom_type_t type) {
  if (!loom_low_type_is_register(type) ||
      loom_low_register_type_class_id(type) !=
          METAL_AIR_CORE_REG_CLASS_ID_VALUE ||
      loom_low_register_type_unit_count(type) != 1) {
    return 0;
  }
  const loom_type_t* value_type = loom_type_register_value_type(type);
  if (value_type == NULL || !loom_type_is_scalar(*value_type)) {
    return 0;
  }
  switch (loom_type_element_type(*value_type)) {
    case LOOM_SCALAR_TYPE_INDEX:
      return 32;
    case LOOM_SCALAR_TYPE_I64:
      return 64;
    default:
      return 0;
  }
}

static iree_status_t loom_metal_index_make_carrier(
    loom_low_lower_context_t* context, bool wide, loom_type_t* out_type) {
  return loom_low_lower_make_typed_register_type(
      context, METAL_AIR_CORE_REG_CLASS_ID_VALUE, 1,
      loom_type_scalar(wide ? LOOM_SCALAR_TYPE_I64 : LOOM_SCALAR_TYPE_INDEX),
      out_type);
}

iree_status_t loom_metal_map_index_value(loom_low_lower_context_t* context,
                                         loom_value_id_t source_value_id,
                                         loom_type_t* out_type) {
  return loom_metal_index_make_carrier(
      context, loom_metal_index_value_is_wide(context, source_value_id),
      out_type);
}

//===----------------------------------------------------------------------===//
// Carrier conversions
//===----------------------------------------------------------------------===//

static const uint32_t kMetalIndexTruncate = METAL_AIR_CORE_DESCRIPTOR_REF_TRUNC;
static const uint32_t kMetalIndexSignExtend =
    METAL_AIR_CORE_DESCRIPTOR_REF_SEXT;
static const uint32_t kMetalIndexZeroExtend =
    METAL_AIR_CORE_DESCRIPTOR_REF_ZEXT;

// Selects the conversion between two different index carrier widths. A native
// carrier holding an unsigned 32-bit payload widens without its sign.
static const uint32_t* loom_metal_index_conversion(loom_value_facts_t facts,
                                                   uint32_t actual_bitwidth,
                                                   uint32_t required_bitwidth) {
  if (actual_bitwidth > required_bitwidth) {
    return &kMetalIndexTruncate;
  }
  return facts.range_lo >= 0 && facts.range_hi > INT32_MAX
             ? &kMetalIndexZeroExtend
             : &kMetalIndexSignExtend;
}

static iree_status_t loom_metal_index_emit_conversion(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    uint32_t descriptor_ref, loom_value_id_t low_value_id,
    loom_type_t result_type, loom_value_id_t* out_low_value_id) {
  const loom_low_lower_resolved_descriptor_t descriptor = {
      .descriptor = loom_low_descriptor_set_descriptor_at(
          loom_low_lower_context_descriptor_set(context), descriptor_ref),
  };
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      context, &descriptor, &low_value_id, 1, loom_named_attr_slice_empty(),
      &result_type, 1, NULL, 0, source_op->location, &op));
  *out_low_value_id = loom_op_const_results(op)[0];
  return iree_ok_status();
}

loom_type_t loom_metal_join_carrier_type(loom_type_t source_type,
                                         loom_type_t lhs, loom_type_t rhs) {
  if (!loom_type_equal(source_type, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX))) {
    return loom_type_none();
  }
  const uint32_t lhs_bitwidth = loom_metal_index_carrier_bitwidth(lhs);
  const uint32_t rhs_bitwidth = loom_metal_index_carrier_bitwidth(rhs);
  if (lhs_bitwidth == 0 || rhs_bitwidth == 0) {
    return loom_type_none();
  }
  return rhs_bitwidth > lhs_bitwidth ? rhs : lhs;
}

bool loom_metal_control_operand_accepts(const loom_fact_context_t* fact_context,
                                        loom_type_t source_type,
                                        loom_value_facts_t source_facts,
                                        loom_type_t actual_type,
                                        loom_type_t required_type) {
  (void)fact_context;
  if (loom_type_kind(loom_metal_join_carrier_type(
          source_type, actual_type, required_type)) == LOOM_TYPE_NONE) {
    return loom_type_equal(actual_type, required_type);
  }
  return loom_metal_index_carrier_bitwidth(required_type) >=
             loom_metal_index_carrier_bitwidth(actual_type) ||
         loom_metal_index_facts_fit_native(source_facts);
}

iree_status_t loom_metal_index_prepare_control_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_value_id_t source_value_id,
    loom_type_t actual_type, loom_type_t required_type, const void** out_plan) {
  (void)user_data;
  *out_plan = NULL;
  const uint32_t actual_bitwidth =
      loom_metal_index_carrier_bitwidth(actual_type);
  const uint32_t required_bitwidth =
      loom_metal_index_carrier_bitwidth(required_type);
  if (!loom_metal_index_is_index(loom_low_lower_context_module(context),
                                 source_value_id) ||
      actual_bitwidth == 0 || required_bitwidth == 0) {
    return loom_low_lower_emit_no_target_contract(context, source_op);
  }
  if (actual_bitwidth != required_bitwidth) {
    *out_plan = loom_metal_index_conversion(
        loom_metal_index_facts(context, source_value_id), actual_bitwidth,
        required_bitwidth);
  }
  return iree_ok_status();
}

iree_status_t loom_metal_index_emit_control_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, loom_value_id_t source_value_id,
    loom_value_id_t low_value_id, loom_type_t required_type, const void* plan,
    loom_value_id_t* out_low_value_id) {
  (void)user_data;
  (void)source_value_id;
  if (plan == NULL) {
    *out_low_value_id = low_value_id;
    return iree_ok_status();
  }
  return loom_metal_index_emit_conversion(context, source_op,
                                          *(const uint32_t*)plan, low_value_id,
                                          required_type, out_low_value_id);
}

//===----------------------------------------------------------------------===//
// Operand materializers
//===----------------------------------------------------------------------===//

typedef struct loom_metal_index_operand_plan_t {
  // Carrier produced for this operand use.
  loom_type_t type;
  // Conversion descriptor from the producer's carrier.
  uint32_t descriptor_ref;
} loom_metal_index_operand_plan_t;

// An operation computes natively when truncating every index operand and
// result to 32 bits loses nothing: each either fits the signed 32-bit domain
// or already lives in the native carrier.
static bool loom_metal_index_op_computes_wide(loom_low_lower_context_t* context,
                                              const loom_op_t* source_op) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const uint16_t value_count =
      source_op->operand_count + source_op->result_count;
  for (uint16_t i = 0; i < value_count; ++i) {
    const loom_value_id_t value_id =
        i < source_op->operand_count
            ? loom_op_const_operands(source_op)[i]
            : loom_op_const_results(source_op)[i - source_op->operand_count];
    if (loom_metal_index_is_index(module, value_id) &&
        !loom_metal_index_facts_fit_native(
            loom_metal_index_facts(context, value_id)) &&
        loom_metal_index_value_is_wide(context, value_id)) {
      return true;
    }
  }
  return false;
}

iree_status_t loom_metal_can_materialize_native_index(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t source_value_id, bool* out_can_materialize) {
  (void)context;
  (void)source_op;
  (void)source_value_id;
  *out_can_materialize = true;
  return iree_ok_status();
}

iree_status_t loom_metal_can_materialize_wide_index(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_value_id_t source_value_id, bool* out_can_materialize) {
  (void)source_value_id;
  *out_can_materialize = loom_metal_index_op_computes_wide(context, source_op);
  return iree_ok_status();
}

static iree_status_t loom_metal_prepare_index_operand(
    loom_low_lower_context_t* context, loom_value_id_t source_value_id,
    bool wide, const void** out_plan) {
  *out_plan = NULL;
  const uint32_t actual_bitwidth = loom_metal_index_carrier_bitwidth(
      loom_low_lower_value_binding_type(context, source_value_id));
  const uint32_t required_bitwidth = wide ? 64 : 32;
  if (actual_bitwidth == 0 || actual_bitwidth == required_bitwidth) {
    return iree_ok_status();
  }
  loom_metal_index_operand_plan_t* plan = NULL;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_allocate_plan_data(context, sizeof(*plan), (void**)&plan));
  IREE_RETURN_IF_ERROR(
      loom_metal_index_make_carrier(context, wide, &plan->type));
  plan->descriptor_ref = *loom_metal_index_conversion(
      loom_metal_index_facts(context, source_value_id), actual_bitwidth,
      required_bitwidth);
  *out_plan = plan;
  return iree_ok_status();
}

iree_status_t loom_metal_prepare_native_index(loom_low_lower_context_t* context,
                                              loom_value_id_t source_value_id,
                                              const void** out_plan) {
  return loom_metal_prepare_index_operand(context, source_value_id,
                                          /*wide=*/false, out_plan);
}

iree_status_t loom_metal_prepare_wide_index(loom_low_lower_context_t* context,
                                            loom_value_id_t source_value_id,
                                            const void** out_plan) {
  return loom_metal_prepare_index_operand(context, source_value_id,
                                          /*wide=*/true, out_plan);
}

loom_type_t loom_metal_materialized_index_type(
    const loom_low_lower_context_t* context, loom_value_id_t source_value_id,
    const void* opaque_plan) {
  const loom_metal_index_operand_plan_t* plan = opaque_plan;
  return plan ? plan->type
              : loom_low_lower_value_binding_type(context, source_value_id);
}

iree_status_t loom_metal_emit_index_operand(loom_low_lower_context_t* context,
                                            const loom_op_t* source_op,
                                            loom_value_id_t source_value_id,
                                            const void* opaque_plan,
                                            loom_value_id_t* out_low_value_id) {
  const loom_value_id_t low_value_id =
      loom_low_lower_lookup_value(context, source_value_id);
  const loom_metal_index_operand_plan_t* plan = opaque_plan;
  if (plan == NULL) {
    *out_low_value_id = low_value_id;
    return iree_ok_status();
  }
  return loom_metal_index_emit_conversion(context, source_op,
                                          plan->descriptor_ref, low_value_id,
                                          plan->type, out_low_value_id);
}

//===----------------------------------------------------------------------===//
// Representation observation
//===----------------------------------------------------------------------===//

typedef enum loom_metal_index_boundary_action_e {
  // Results are index producers with no carrier inherited from operands.
  LOOM_METAL_INDEX_BOUNDARY_RESULT = 0,
  // An unproven result inherits the carrier of every unproven index operand.
  LOOM_METAL_INDEX_BOUNDARY_ARITHMETIC = 1,
  // As ARITHMETIC, but only the shifted operand; counts never set the width.
  LOOM_METAL_INDEX_BOUNDARY_SHIFT = 2,
  // index.cast: a fixed-width input outside the native domain is wide.
  LOOM_METAL_INDEX_BOUNDARY_CAST = 3,
  // scf.for: the induction variable covers every bound.
  LOOM_METAL_INDEX_BOUNDARY_LOOP = 4,
} loom_metal_index_boundary_action_t;

static const loom_low_representation_candidate_t kMetalIndexAnyCarrier[] = {
    {.representation = LOOM_METAL_INDEX_REPRESENTATION_NATIVE},
    // Apple GPUs emulate 64-bit integer arithmetic.
    {.representation = LOOM_METAL_INDEX_REPRESENTATION_WIDE,
     .cost = {.runtime = 1, .code_size = 1}},
};
static const loom_low_representation_candidate_t kMetalIndexWideCarrier = {
    .representation = LOOM_METAL_INDEX_REPRESENTATION_WIDE,
};

static void loom_metal_index_require_wide(
    loom_value_id_t value_id,
    loom_low_lower_representation_recorder_t* recorder) {
  loom_low_lower_representation_record_candidates(recorder, value_id,
                                                  &kMetalIndexWideCarrier, 1);
}

// Records the carriers |value_id| admits: only the wide carrier when its facts
// need one, either carrier otherwise.
static void loom_metal_index_constrain(
    loom_low_lower_context_t* context, loom_value_id_t value_id,
    loom_low_lower_representation_recorder_t* recorder) {
  if (!loom_metal_index_is_index(loom_low_lower_context_module(context),
                                 value_id)) {
    return;
  }
  if (loom_metal_index_fact_bitwidth(context, value_id) == 64) {
    loom_metal_index_require_wide(value_id, recorder);
  } else if (!loom_low_lower_representation_component_is_constrained(
                 recorder, value_id)) {
    loom_low_lower_representation_record_candidates(
        recorder, value_id, kMetalIndexAnyCarrier,
        IREE_ARRAYSIZE(kMetalIndexAnyCarrier));
  }
}

static void loom_metal_index_constrain_all(
    loom_low_lower_context_t* context, const loom_value_id_t* value_ids,
    iree_host_size_t value_count,
    loom_low_lower_representation_recorder_t* recorder) {
  for (iree_host_size_t i = 0; i < value_count; ++i) {
    loom_metal_index_constrain(context, value_ids[i], recorder);
  }
}

// Joins an index |value_id| whose facts cannot prove a native value with
// |producer_id| when the producer cannot prove one either.
static void loom_metal_index_inherit(
    loom_low_lower_context_t* context, loom_value_id_t value_id,
    loom_value_id_t producer_id,
    loom_low_lower_representation_recorder_t* recorder) {
  if (loom_metal_index_is_index(loom_low_lower_context_module(context),
                                producer_id) &&
      !loom_metal_index_facts_fit_native(
          loom_metal_index_facts(context, producer_id))) {
    loom_low_lower_representation_record_union(recorder, value_id, producer_id);
  }
}

static bool loom_metal_index_observe_relation(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, const loom_value_relation_t* relation,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  (void)source_op;
  const loom_module_t* module = loom_low_lower_context_module(context);
  if (!loom_metal_index_is_index(module, relation->source_value_id) ||
      !loom_metal_index_is_index(module, relation->destination_value_id)) {
    return false;
  }
  switch (relation->kind) {
    case LOOM_VALUE_RELATION_TIED_RESULT:
    case LOOM_VALUE_RELATION_FACT_IDENTITY:
    case LOOM_VALUE_RELATION_VALUE_ALIAS:
    case LOOM_VALUE_RELATION_CFG_ARGUMENT:
    case LOOM_VALUE_RELATION_LOOP_CARRIED:
    case LOOM_VALUE_RELATION_LOOP_BYPASS:
    case LOOM_VALUE_RELATION_REGION_RESULT:
      loom_metal_index_constrain(context, relation->source_value_id, recorder);
      loom_metal_index_constrain(context, relation->destination_value_id,
                                 recorder);
      return true;
    default:
      return false;
  }
}

static void loom_metal_index_observe_cast(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_value_id_t input = loom_index_cast_input(source_op);
  const loom_value_id_t result = loom_index_cast_result(source_op);
  if (!loom_metal_index_is_index(module, result) ||
      loom_metal_index_facts_fit_native(
          loom_metal_index_facts(context, result))) {
    return;
  }
  if (loom_metal_index_is_index(module, input)) {
    loom_metal_index_inherit(context, result, input, recorder);
  } else if (!loom_metal_index_facts_fit_native(
                 loom_metal_index_facts(context, input))) {
    // A fixed-width payload resolves an envelope the index facts cannot.
    loom_metal_index_require_wide(result, recorder);
  }
}

static void loom_metal_index_observe_loop(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_value_id_t induction =
      loom_region_const_entry_block(loom_scf_for_body(source_op))->arg_ids[0];
  if (!loom_metal_index_is_index(loom_low_lower_context_module(context),
                                 induction)) {
    return;
  }
  loom_metal_index_constrain(context, induction, recorder);
  // Lower bound, upper bound and step.
  const loom_value_id_t* bounds = loom_op_const_operands(source_op);
  for (uint16_t i = 0; i < 3; ++i) {
    if (loom_metal_index_fact_bitwidth(context, bounds[i]) == 64) {
      loom_metal_index_require_wide(induction, recorder);
    } else {
      loom_metal_index_inherit(context, induction, bounds[i], recorder);
    }
  }
}

static void loom_metal_index_observe_boundary(
    void* user_data, uint8_t action,
    loom_low_lower_representation_boundary_flags_t flags,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  (void)flags;
  const loom_value_id_t* results = loom_op_const_results(source_op);
  loom_metal_index_constrain_all(context, results, source_op->result_count,
                                 recorder);
  switch ((loom_metal_index_boundary_action_t)action) {
    case LOOM_METAL_INDEX_BOUNDARY_RESULT:
      return;
    case LOOM_METAL_INDEX_BOUNDARY_ARITHMETIC:
    case LOOM_METAL_INDEX_BOUNDARY_SHIFT: {
      const uint16_t operand_count = action == LOOM_METAL_INDEX_BOUNDARY_SHIFT
                                         ? 1
                                         : source_op->operand_count;
      for (uint16_t i = 0; i < source_op->result_count; ++i) {
        if (!loom_metal_index_is_index(loom_low_lower_context_module(context),
                                       results[i]) ||
            loom_metal_index_facts_fit_native(
                loom_metal_index_facts(context, results[i]))) {
          continue;
        }
        for (uint16_t j = 0; j < operand_count; ++j) {
          loom_metal_index_inherit(context, results[i],
                                   loom_op_const_operands(source_op)[j],
                                   recorder);
        }
      }
      return;
    }
    case LOOM_METAL_INDEX_BOUNDARY_CAST:
      loom_metal_index_observe_cast(context, source_op, recorder);
      return;
    case LOOM_METAL_INDEX_BOUNDARY_LOOP:
      loom_metal_index_observe_loop(context, source_op, recorder);
      return;
  }
}

static void loom_metal_index_observe_callable(
    void* user_data,
    loom_low_lower_representation_callable_boundary_kind_t kind,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  const loom_module_t* module = loom_low_lower_context_module(context);
  if (kind == LOOM_LOW_LOWER_REPRESENTATION_CALLABLE_DEFINITION) {
    uint16_t argument_count = 0;
    const loom_value_id_t* argument_ids = loom_func_like_arg_ids(
        loom_func_like_const_cast(module, source_op), &argument_count);
    loom_metal_index_constrain_all(context, argument_ids, argument_count,
                                   recorder);
    return;
  }
  loom_metal_index_constrain_all(context, loom_op_const_operands(source_op),
                                 source_op->operand_count, recorder);
  if (kind != LOOM_LOW_LOWER_REPRESENTATION_CALLABLE_CALL) {
    return;
  }
  // A retained call returns the callee's planned carriers: a wide result
  // stays wide in the caller even when its facts cannot tell.
  const loom_low_lower_call_interface_t* interface =
      loom_low_lower_context_call_interface(context, source_op);
  const loom_value_id_t* results = loom_op_const_results(source_op);
  for (uint16_t i = 0; i < source_op->result_count; ++i) {
    if (interface != NULL && i < interface->result_count &&
        loom_metal_index_is_index(module, results[i]) &&
        loom_metal_index_carrier_bitwidth(interface->result_types[i]) == 64) {
      loom_metal_index_require_wide(results[i], recorder);
    } else {
      loom_metal_index_constrain(context, results[i], recorder);
    }
  }
}

static void loom_metal_index_observe_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, uint16_t source_operand_index,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  loom_metal_index_constrain(
      context, loom_op_const_operands(source_op)[source_operand_index],
      recorder);
}

#define LOOM_METAL_INDEX_BOUNDARY(op_kind, action) \
  {op_kind, LOOM_METAL_INDEX_BOUNDARY_##action,    \
   LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS}

// Rows are ordered by operation kind within each dialect span.
static const loom_low_lower_representation_boundary_t kMetalIndexBoundaries[] =
    {
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_SCF_FOR, LOOP),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_SCF_SELECT, ARITHMETIC),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_CONSTANT, RESULT),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_CAST, CAST),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_ADD, ARITHMETIC),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_SUB, ARITHMETIC),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_MUL, ARITHMETIC),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_DIV, ARITHMETIC),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_REM, ARITHMETIC),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_DIVREM, ARITHMETIC),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_MIN, ARITHMETIC),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_MAX, ARITHMETIC),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_MADD, ARITHMETIC),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_ANDI, ARITHMETIC),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_ORI, ARITHMETIC),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_XORI, ARITHMETIC),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_SHLI, SHIFT),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_SHRSI, SHIFT),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_SHRUI, SHIFT),
        // Bit counts are defined on the native carrier.
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_CTLZI, RESULT),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_CTTZI, RESULT),
        LOOM_METAL_INDEX_BOUNDARY(LOOM_OP_INDEX_CTPOPI, RESULT),
};
static const loom_low_lower_representation_boundary_span_t
    kMetalIndexBoundarySpans[LOOM_DIALECT_INDEX - LOOM_DIALECT_SCF + 1] = {
        [LOOM_DIALECT_SCF - LOOM_DIALECT_SCF] = {0, 2},
        [LOOM_DIALECT_INDEX - LOOM_DIALECT_SCF] = {2, 20},
};
static_assert(IREE_ARRAYSIZE(kMetalIndexBoundaries) == 22,
              "index boundary spans must cover every row");

static const loom_low_lower_representation_provider_t kMetalIndexProvider = {
    .relation = loom_metal_index_observe_relation,
    .observe_boundary = loom_metal_index_observe_boundary,
    .observe_callable_boundary = loom_metal_index_observe_callable,
    .observe_unclaimed_operand = loom_metal_index_observe_operand,
    .boundaries = kMetalIndexBoundaries,
    .boundary_spans = kMetalIndexBoundarySpans,
    .boundary_count = IREE_ARRAYSIZE(kMetalIndexBoundaries),
    .boundary_dialect_base_id = LOOM_DIALECT_SCF,
    .boundary_dialect_count = IREE_ARRAYSIZE(kMetalIndexBoundarySpans),
    .relation_mask = LOOM_VALUE_RELATION_MASK_ALL,
};

const loom_low_lower_source_plan_observer_t loom_metal_index_observer = {
    .begin = loom_low_lower_representation_observer_begin,
    .observe = loom_low_lower_representation_observer_observe,
    .end = loom_low_lower_representation_observer_end,
    .user_data = (void*)&kMetalIndexProvider,
};
