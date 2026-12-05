// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/error/error_catalog.h"
#include "loom/ir/module.h"
#include "loom/target/arch/metal/contracts/air_core.h"
#include "loom/target/arch/metal/contracts/air_core_lower_rules.h"
#include "loom/target/arch/metal/descriptors/descriptors.h"
#include "loom/target/arch/metal/lower/abi.h"
#include "loom/target/arch/metal/lower/control_operands.h"
#include "loom/target/arch/metal/lower/global.h"
#include "loom/target/arch/metal/lower/index.h"
#include "loom/target/arch/metal/lower/lower.h"
#include "loom/target/arch/metal/lower/matrix.h"
#include "loom/target/arch/metal/records/target_records.h"
#include "loom/util/fact_extensions.h"

// AIR vectors up to 16 lanes: MSL spells at most four, but the Apple backend
// legalizes wider LLVM vectors. Matches _MAXIMUM_VECTOR_LANES in contracts.py.
#define LOOM_METAL_MAX_VECTOR_LANES 16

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
      !loom_type_is_all_static(source_type)) {
    return false;
  }
  uint64_t lane_count = 0;
  if (!loom_type_static_element_count(source_type, &lane_count) ||
      lane_count == 0 || lane_count > LOOM_METAL_MAX_VECTOR_LANES) {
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

static bool loom_metal_source_vector_carrier_supported(
    void* user_data, const loom_target_facts_t* target_facts,
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t value_id, loom_type_t source_type) {
  (void)user_data;
  (void)target_facts;
  (void)module;
  (void)fact_table;
  (void)value_id;
  return loom_metal_source_type_is_value(source_type);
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
  if (loom_metal_source_type_is_value(source_type)) {
    return loom_low_lower_make_typed_register_type(
        context, METAL_AIR_CORE_REG_CLASS_ID_VALUE, 1, source_type,
        out_low_type);
  }
  return iree_ok_status();
}

#include "loom/target/arch/metal/contracts/tables.inl"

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
    .source_plan_observer = &loom_metal_index_observer,
    .select_op = {.fn = loom_metal_select_op, .user_data = NULL},
    .emit_op = {.fn = loom_metal_emit_op, .user_data = NULL},
    .descriptor_matrix =
        {
            .options = loom_metal_descriptor_matrix_options,
            .query = loom_metal_descriptor_matrix_query,
        },
    .contract = LOOM_METAL_CONTRACT,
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
