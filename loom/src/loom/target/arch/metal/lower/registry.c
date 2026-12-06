// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/diagnostics.h"
#include "loom/error/error_catalog.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/vector/fragment.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/target/arch/metal/contracts/air_core.h"
#include "loom/target/arch/metal/contracts/air_core_lower_rules.h"
#include "loom/target/arch/metal/descriptors/descriptors.h"
#include "loom/target/arch/metal/lower/abi.h"
#include "loom/target/arch/metal/lower/control_operands.h"
#include "loom/target/arch/metal/lower/global.h"
#include "loom/target/arch/metal/lower/index.h"
#include "loom/target/arch/metal/lower/lower.h"
#include "loom/target/arch/metal/lower/matrix.h"
#include "loom/target/arch/metal/lower/matrix_fragment.h"
#include "loom/target/arch/metal/lower/source_representation.h"
#include "loom/target/arch/metal/records/target_records.h"
#include "loom/util/fact_extensions.h"
#include "loom/util/fact_table.h"

static bool loom_metal_scalar_type_is_value(loom_scalar_type_t scalar_type) {
  switch (scalar_type) {
    case LOOM_SCALAR_TYPE_I1:
    case LOOM_SCALAR_TYPE_I8:
    case LOOM_SCALAR_TYPE_I16:
    case LOOM_SCALAR_TYPE_I32:
    case LOOM_SCALAR_TYPE_I64:
    case LOOM_SCALAR_TYPE_INDEX:
    case LOOM_SCALAR_TYPE_OFFSET:
    case LOOM_SCALAR_TYPE_F16:
    case LOOM_SCALAR_TYPE_BF16:
    case LOOM_SCALAR_TYPE_F32:
    // FP8 values are byte payloads; the AIR writer spells them as i8.
    case LOOM_SCALAR_TYPE_F8E4M3:
    case LOOM_SCALAR_TYPE_F8E5M2:
      return true;
    default:
      return false;
  }
}

bool loom_metal_source_type_is_value(loom_type_t source_type) {
  if (loom_type_is_scalar(source_type)) {
    return loom_metal_scalar_type_is_value(loom_type_element_type(source_type));
  }
  if (!loom_type_is_vector(source_type) ||
      loom_type_rank(source_type) != 1 ||
      !loom_type_is_all_static(source_type)) {
    return false;
  }
  uint64_t lane_count = 0;
  if (!loom_type_static_element_count(source_type, &lane_count) ||
      lane_count == 0 || lane_count > LOOM_METAL_VALUE_MAX_LANES) {
    return false;
  }
  return loom_metal_scalar_type_is_value(loom_type_element_type(source_type));
}

// FP8 values reach target-low as byte payloads (see
// loom_metal_scalar_type_is_value).
static bool loom_metal_source_type_supported(void* user_data,
                                             const loom_module_t* module,
                                             loom_type_t source_type) {
  (void)user_data;
  (void)module;
  return loom_metal_source_type_is_value(source_type);
}

// Tensor-operation matmul2d operands hold up to 32 elements per lane (a 32x32
// tile), past the general carrier. Only targets with neural accelerators carry
// these payloads (the element types of kLoomMetalTensorOpsTypes), so other
// targets keep their vector planning.
static bool loom_metal_source_type_is_wide_value(loom_type_t source_type) {
  if (!loom_type_is_vector(source_type) ||
      !loom_type_is_all_static(source_type)) {
    return false;
  }
  uint64_t lane_count = 0;
  if (!loom_type_static_element_count(source_type, &lane_count) ||
      lane_count <= LOOM_METAL_VALUE_MAX_LANES ||
      lane_count > LOOM_METAL_WIDE_VALUE_MAX_LANES) {
    return false;
  }
  switch (loom_type_element_type(source_type)) {
    case LOOM_SCALAR_TYPE_F16:
    case LOOM_SCALAR_TYPE_BF16:
    case LOOM_SCALAR_TYPE_F32:
    case LOOM_SCALAR_TYPE_I8:
    case LOOM_SCALAR_TYPE_I32:
      return true;
    default:
      return false;
  }
}

// A wide value is carried whole only as a tensor-operation matrix fragment or
// the payload a vector.fragment interprets as one. Every other wide value keeps
// the 16-lane vector banks its operations have rows for, as on targets without
// neural accelerators.
static bool loom_metal_value_is_matrix_fragment(
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t value_id) {
  if (module == NULL || value_id == LOOM_VALUE_ID_INVALID) {
    return false;
  }
  loom_vector_fragment_fact_t fragment;
  if (fact_table != NULL &&
      loom_vector_fragment_fact_query_value_facts(
          &fact_table->context,
          loom_value_fact_table_lookup(fact_table, value_id), &fragment) &&
      loom_vector_fragment_fact_has_matrix_shape(fragment)) {
    return true;
  }
  const loom_value_t* value = loom_module_value(module, value_id);
  const loom_use_t* use = NULL;
  loom_value_for_each_use(value, use) {
    if (loom_vector_fragment_isa(loom_use_user_op(*use))) {
      return true;
    }
  }
  return false;
}

static bool loom_metal_source_vector_carrier_supported(
    void* user_data, const loom_target_facts_t* target_facts,
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t value_id, loom_type_t source_type) {
  (void)user_data;
  if (loom_metal_source_type_is_value(source_type)) {
    return true;
  }
  return target_facts != NULL &&
         iree_all_bits_set(
             loom_metal_target_matrix_features(target_facts->selector),
             LOOM_METAL_MATRIX_FEATURE_TENSOR_OPS) &&
         loom_metal_source_type_is_wide_value(source_type) &&
         loom_metal_value_is_matrix_fragment(module, fact_table, value_id);
}

static iree_status_t loom_metal_map_type(void* user_data,
                                         loom_low_lower_context_t* context,
                                         const loom_op_t* source_op,
                                         loom_type_t source_type,
                                         loom_type_t* out_low_type) {
  (void)user_data;
  (void)source_op;
  if (loom_type_is_buffer(source_type) || loom_type_is_view(source_type)) {
    return loom_low_lower_make_register_type(
        context, METAL_AIR_CORE_REG_CLASS_ID_PTR_DEVICE, 1, out_low_type);
  }
  // metal.value holds every scalar and vector type and its descriptors are
  // type-polymorphic, so the register carries the semantic value type the AIR
  // writer needs to spell each LLVM value.
  if (loom_metal_source_type_is_value(source_type) ||
      loom_metal_source_type_is_wide_value(source_type)) {
    return loom_low_lower_make_typed_register_type(
        context, METAL_AIR_CORE_REG_CLASS_ID_VALUE, 1, source_type,
        out_low_type);
  }
  return iree_ok_status();
}

#include "loom/target/arch/metal/contracts/tables.inl"

static iree_status_t loom_metal_preselect_op(void* user_data,
                                             loom_low_lower_context_t* context,
                                             const loom_op_t* source_op,
                                             loom_low_lower_plan_t* out_plan) {
  (void)user_data;
  return loom_metal_matrix_fragment_select_op(context, source_op, out_plan);
}

static iree_status_t loom_metal_finalize_plan(void* user_data,
                                              loom_low_lower_context_t* context,
                                              const loom_op_t* source_op,
                                              loom_low_lower_plan_t plan) {
  (void)user_data;
  if (loom_metal_matrix_fragment_plan_isa(plan)) {
    return loom_metal_matrix_fragment_finalize_plan(context, source_op, plan);
  }
  return iree_ok_status();
}

static iree_status_t loom_metal_lower_emit_op(void* user_data,
                                              loom_low_lower_context_t* context,
                                              const loom_op_t* source_op,
                                              loom_low_lower_plan_t plan) {
  if (loom_metal_matrix_fragment_plan_isa(plan)) {
    return loom_metal_matrix_fragment_emit_op(context, source_op, plan);
  }
  return loom_metal_emit_op(user_data, context, source_op, plan);
}

static const uint16_t kMetalVectorPacketBitCounts[] = {
    256u, 128u, 64u, 32u, 16u, 8u,
};
static const uint16_t kMetalVectorPacketLaneCounts[] = {4u, 3u, 2u, 1u};
static const loom_target_vector_packet_lane_limit_t
    kMetalVectorPacketStructuralLaneLimits[] = {
        {LOOM_SCALAR_TYPE_I1, 4u},     {LOOM_SCALAR_TYPE_I8, 4u},
        {LOOM_SCALAR_TYPE_F8E4M3, 4u}, {LOOM_SCALAR_TYPE_F8E5M2, 4u},
        {LOOM_SCALAR_TYPE_I16, 4u},    {LOOM_SCALAR_TYPE_I32, 4u},
        {LOOM_SCALAR_TYPE_I64, 4u},    {LOOM_SCALAR_TYPE_F16, 4u},
        {LOOM_SCALAR_TYPE_BF16, 4u},   {LOOM_SCALAR_TYPE_F32, 4u},
};
static_assert(IREE_ARRAYSIZE(kMetalVectorPacketLaneCounts) <=
                  LOOM_TARGET_VECTOR_PACKET_LANE_COUNT_LIMIT,
              "packet lane candidates exceed the shared planner capacity");

static const loom_target_vector_packet_policy_t kMetalVectorPacketPolicy = {
    .native_bit_counts = kMetalVectorPacketBitCounts,
    .native_lane_counts = kMetalVectorPacketLaneCounts,
    .index_bit_count = 32u,
    .offset_bit_count = 64u,
    .flags = LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_DYNAMIC_WINDOW_REPLAY |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_MEMORY_ROOT_COMPONENTS |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_DYNAMIC_SNAPSHOT_SELECTION |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_BOUNDARY_PROJECTION |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_NO_PRIVATE_STAGING |
             LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_REPLAY_REQUIRES_CONTRACT,
    .structural_lane_limits = kMetalVectorPacketStructuralLaneLimits,
    .maximum_unpacketized_bit_count = 256u,
    .maximum_component_expansion_op_count = 128u,
    .native_bit_count_count = IREE_ARRAYSIZE(kMetalVectorPacketBitCounts),
    .native_lane_count_count = IREE_ARRAYSIZE(kMetalVectorPacketLaneCounts),
    .structural_lane_limit_count =
        IREE_ARRAYSIZE(kMetalVectorPacketStructuralLaneLimits),
};

// Workgroup allocations become threadgroup storage reservations; the shared
// Low verifier enforces the profile's threadgroup memory limit. Private
// allocations become per-thread storage reservations, spelled as allocas.
static const loom_low_lower_function_storage_mapping_t kMetalFunctionStorage[] =
    {
        {LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, LOOM_STORAGE_SPACE_WORKGROUP,
         METAL_AIR_CORE_REG_CLASS_ID_PTR_THREADGROUP},
        {LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP, LOOM_STORAGE_SPACE_WORKGROUP,
         METAL_AIR_CORE_REG_CLASS_ID_PTR_THREADGROUP,
         LOOM_LOW_LOWER_FUNCTION_STORAGE_SOURCE_SCALAR_VIEW},
        {LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE, LOOM_STORAGE_SPACE_PRIVATE,
         METAL_AIR_CORE_REG_CLASS_ID_PTR_THREAD},
        {LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE, LOOM_STORAGE_SPACE_PRIVATE,
         METAL_AIR_CORE_REG_CLASS_ID_PTR_THREAD,
         LOOM_LOW_LOWER_FUNCTION_STORAGE_SOURCE_SCALAR_VIEW},
};

// Buffers and views rooted in workgroup storage are threadgroup pointers and
// those rooted in private storage are thread pointers; every other buffer or
// view is a device pointer (see loom_metal_map_type).
static iree_status_t loom_metal_map_value(void* user_data,
                                          loom_low_lower_context_t* context,
                                          const loom_op_t* source_op,
                                          loom_value_id_t source_value_id,
                                          loom_type_t source_type,
                                          loom_type_t* out_low_type) {
  const bool is_buffer = loom_type_is_buffer(source_type);
  if (is_buffer || loom_type_is_view(source_type)) {
    const loom_value_fact_table_t* fact_table =
        loom_low_lower_context_fact_table(context);
    uint8_t memory_space = LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN;
    if (fact_table != NULL) {
      const loom_value_facts_t facts =
          loom_value_fact_table_lookup(fact_table, source_value_id);
      if (is_buffer) {
        loom_value_fact_buffer_reference_t reference = {0};
        if (loom_value_facts_query_buffer_reference(&fact_table->context, facts,
                                                    &reference)) {
          memory_space = reference.memory_space;
        }
      } else {
        loom_value_fact_view_reference_t reference = {0};
        if (loom_value_facts_query_view_reference(&fact_table->context, facts,
                                                  &reference)) {
          memory_space = reference.memory_space;
        }
      }
    }
    if (memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
      return loom_low_lower_make_register_type(
          context, METAL_AIR_CORE_REG_CLASS_ID_PTR_THREADGROUP, 1,
          out_low_type);
    }
    if (memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_PRIVATE) {
      return loom_low_lower_make_register_type(
          context, METAL_AIR_CORE_REG_CLASS_ID_PTR_THREAD, 1, out_low_type);
    }
  }
  if (loom_type_equal(source_type, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX))) {
    return loom_metal_map_index_value(context, source_value_id, out_low_type);
  }
  return loom_metal_map_type(user_data, context, source_op, source_type,
                             out_low_type);
}

// AIR's only 64-bit atomics are the void device-memory
// air.atomic.global.{min,max}.u.i64 reductions; every other 64-bit atomic is
// absent from the hardware. Those forms get a capability diagnostic here rather
// than a type mismatch against the narrower contract rows. Supported widths,
// and unsigned min/max reductions in any memory space, fall through to the
// generated contract.
//
// Apple GPUs have no threadgroup floating-point atomic arithmetic, so those
// updates are rejected here as well: once the contract rows reject them, the
// generic view legalizer would otherwise decompose them into a
// compare-exchange loop. Exchange only moves bits and stays in the contract.
static iree_string_view_t loom_metal_atomic_operation_name(
    const loom_op_t* op) {
  switch (op->kind) {
    case LOOM_OP_VIEW_ATOMIC_REDUCE:
      return IREE_SV("reduction");
    case LOOM_OP_VIEW_ATOMIC_RMW:
      return IREE_SV("read-modify-write");
    case LOOM_OP_VIEW_ATOMIC_CMPXCHG:
      return IREE_SV("compare-exchange");
    case LOOM_OP_VIEW_ATOMIC_LOAD:
      return IREE_SV("load");
    case LOOM_OP_VIEW_ATOMIC_STORE:
      return IREE_SV("store");
    default:
      return iree_string_view_empty();
  }
}

// Returns the threadgroup floating update named by |kind|, or an empty string
// for kinds Metal provides in threadgroup memory.
static iree_string_view_t loom_metal_threadgroup_float_atomic_name(
    loom_atomic_kind_t kind) {
  switch (kind) {
    case LOOM_ATOMIC_KIND_ADDF:
      return IREE_SV("threadgroup floating-point addition");
    case LOOM_ATOMIC_KIND_MINIMUMF:
    case LOOM_ATOMIC_KIND_MINNUMF:
      return IREE_SV("threadgroup floating-point minimum");
    case LOOM_ATOMIC_KIND_MAXIMUMF:
    case LOOM_ATOMIC_KIND_MAXNUMF:
      return IREE_SV("threadgroup floating-point maximum");
    default:
      return iree_string_view_empty();
  }
}

static iree_status_t loom_metal_reject_atomic(
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op, uint32_t bit_count,
    iree_string_view_t operation, iree_string_view_t available,
    loom_target_contract_query_result_t* out_result) {
  loom_target_contract_rejection_t* rejection = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      environment->arena, sizeof(*rejection), (void**)&rejection));
  loom_diagnostic_param_t* params = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      environment->arena, 8, sizeof(*params), (void**)&params));
  const loom_target_bundle_t* bundle =
      loom_target_contract_query_environment_bundle(environment);
  params[0] = loom_param_string(loom_low_diagnostic_string_or_placeholder(
      bundle->name, IREE_SV("<empty>")));
  params[1] = loom_param_string(loom_low_diagnostic_string_or_placeholder(
      bundle->export_plan->name, IREE_SV("<empty>")));
  params[2] = loom_param_string(loom_low_diagnostic_string_or_placeholder(
      bundle->config->name, IREE_SV("<empty>")));
  params[3] = loom_param_string(loom_low_diagnostic_symbol_name(
      environment->module, loom_func_like_callee(environment->function)));
  params[4] = loom_param_string(loom_op_name(environment->module, source_op));
  params[5] = loom_param_u32(bit_count);
  params[6] = loom_param_string(operation);
  params[7] = loom_param_string(available);
  *rejection = (loom_target_contract_rejection_t){
      .error_ref = LOOM_ERR_TARGET_098_REF,
      .params = params,
      .param_count = 8,
  };
  out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_TERMINAL_REJECTION;
  out_result->rejection = rejection;
  return iree_ok_status();
}

static iree_status_t loom_metal_query_atomic_contract(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op,
    loom_target_contract_query_result_t* out_result) {
  (void)user_data;
  *out_result = loom_target_contract_query_result_empty();
  const iree_string_view_t operation =
      loom_metal_atomic_operation_name(source_op);
  if (iree_string_view_is_empty(operation)) {
    return iree_ok_status();
  }
  if (loom_view_atomic_reduce_isa(source_op)) {
    const loom_atomic_kind_t kind = loom_view_atomic_reduce_kind(source_op);
    if (kind == LOOM_ATOMIC_KIND_MINUI || kind == LOOM_ATOMIC_KIND_MAXUI) {
      return iree_ok_status();
    }
  }
  const loom_value_id_t* operands = loom_op_const_operands(source_op);
  loom_value_id_t view = 0;
  uint32_t bit_count = 0;
  for (uint16_t i = 0; i < source_op->operand_count; ++i) {
    const loom_type_t type =
        loom_module_value_type(environment->module, operands[i]);
    if (loom_type_is_view(type)) {
      view = operands[i];
      bit_count = loom_scalar_type_bitwidth(loom_type_element_type(type));
      break;
    }
  }
  if (bit_count == 64) {
    return loom_metal_reject_atomic(
        environment, source_op, bit_count, operation,
        IREE_SV("Metal provides only device-memory unsigned min/max "
                "reductions on 64-bit elements"),
        out_result);
  }

  iree_string_view_t float_update = iree_string_view_empty();
  if (loom_view_atomic_reduce_isa(source_op)) {
    float_update = loom_metal_threadgroup_float_atomic_name(
        loom_view_atomic_reduce_kind(source_op));
  } else if (loom_view_atomic_rmw_isa(source_op)) {
    float_update = loom_metal_threadgroup_float_atomic_name(
        loom_view_atomic_rmw_kind(source_op));
  }
  if (iree_string_view_is_empty(float_update) ||
      environment->fact_table == NULL) {
    return iree_ok_status();
  }
  loom_value_fact_view_reference_t reference = {0};
  if (!loom_value_facts_query_view_reference(
          &environment->fact_table->context,
          loom_value_fact_table_lookup(environment->fact_table, view),
          &reference) ||
      reference.memory_space != LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
    return iree_ok_status();
  }
  return loom_metal_reject_atomic(
      environment, source_op, bit_count, float_update,
      IREE_SV("Apple GPUs have no threadgroup floating-point atomic "
              "arithmetic and atomics are not emulated; reduce through "
              "subgroup or workgroup collectives, or update device memory"),
      out_result);
}

static const loom_low_lower_policy_t kMetalLowLowerPolicy = {
    .function_storage = {kMetalFunctionStorage,
                         IREE_ARRAYSIZE(kMetalFunctionStorage)},
    .bulk_memory_policy = {.memory_spaces =
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_UNKNOWN) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_GLOBAL) |
                               (1u << LOOM_VALUE_FACT_MEMORY_SPACE_GENERIC),
                           .scalar_byte_widths = 1 | 2 | 4 | 8,
                           .vector_byte_widths = 16,
                           .scalar_alignment = 1,
                           .vector_alignment = 4},
    .name = IREE_SVL("metal-lower"),
    .error_catalog = &loom_error_catalog_core,
    .vector_packet_policy = &kMetalVectorPacketPolicy,
    .map_type = {.fn = loom_metal_map_type, .user_data = NULL},
    .source_type_supported = {.fn = loom_metal_source_type_supported,
                              .user_data = NULL},
    .map_value = {.fn = loom_metal_map_value, .user_data = NULL},
    .map_argument = {.fn = loom_metal_map_argument, .user_data = NULL},
    .map_abi_layout = {.fn = loom_metal_map_abi_layout, .user_data = NULL},
    .source_vector_carrier_supported =
        {
            .fn = loom_metal_source_vector_carrier_supported,
            .user_data = NULL,
        },
    .source_function_vector_carrier_supported =
        {
            .fn = loom_metal_source_vector_carrier_supported,
            .user_data = NULL,
        },
    .join_result_type = loom_metal_join_carrier_type,
    .control_operand = {.accepts = loom_metal_control_operand_accepts,
                        .prepare = loom_metal_prepare_control_operand,
                        .emit = loom_metal_emit_control_operand},
    .source_plan_observer = &loom_metal_source_representation_observer,
    .preselect_op = {.fn = loom_metal_preselect_op, .user_data = NULL},
    .select_op = {.fn = loom_metal_select_op, .user_data = NULL},
    .finalize_plan = {.fn = loom_metal_finalize_plan, .user_data = NULL},
    .emit_op = {.fn = loom_metal_lower_emit_op, .user_data = NULL},
    .descriptor_matrix =
        {
            .options = loom_metal_descriptor_matrix_options,
            .query = loom_metal_descriptor_matrix_query,
        },
    .contract = LOOM_METAL_CONTRACT,
    .query_op_contract =
        {
            .fn = loom_metal_query_atomic_contract,
            .user_data = NULL,
            .first_op_kind = LOOM_OP_VIEW_ATOMIC_REDUCE,
            .op_kind_count =
                LOOM_OP_VIEW_ATOMIC_STORE - LOOM_OP_VIEW_ATOMIC_REDUCE + 1,
            .first_terminal_rejection_op_kind = LOOM_OP_VIEW_ATOMIC_REDUCE,
            .terminal_rejection_op_kind_count =
                LOOM_OP_VIEW_ATOMIC_STORE - LOOM_OP_VIEW_ATOMIC_REDUCE + 1,
        },
};

const loom_low_lower_policy_t* loom_metal_low_lower_policy(void) {
  return &kMetalLowLowerPolicy;
}

void loom_metal_low_lower_policy_registry_initialize(
    loom_low_lower_policy_registry_t* out_registry) {
  static const loom_low_lower_policy_registry_entry_t kEntries[] = {
      {
          .contract_set_stable_id = LOOM_METAL_AIR_CORE_STABLE_ID,
          .policy = &kMetalLowLowerPolicy,
      },
  };
  loom_low_lower_policy_registry_initialize_from_entries(
      kEntries, IREE_ARRAYSIZE(kEntries), out_registry);
}
