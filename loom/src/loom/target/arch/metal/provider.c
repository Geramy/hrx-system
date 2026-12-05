// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/provider.h"

#include "loom/ir/module.h"
#include "loom/ops/vector/ops.h"
#include "loom/pass/builder.h"
#include "loom/target/arch/metal/descriptors/descriptors.h"
#include "loom/target/arch/metal/descriptors/low_registry.h"
#include "loom/target/arch/metal/fragment_legalization.h"
#include "loom/target/arch/metal/low_verify.h"
#include "loom/target/arch/metal/lower/lower.h"
#include "loom/target/arch/metal/math_policy.h"
#include "loom/target/arch/metal/ops/ops.h"
#include "loom/target/arch/metal/ops/registry.h"
#include "loom/target/arch/metal/records/target_records.h"
#include "loom/transforms/kernel/target_legalization.h"
#include "loom/transforms/pipeline/workgroup.h"
#include "loom/transforms/vector/packet_legalization.h"
#include "loom/transforms/vector/shape_legalization.h"
#include "loom/transforms/vector/to_scalar.h"

static iree_status_t loom_metal_profile_project_facts(
    const loom_target_profile_t* profile, iree_arena_allocator_t* arena,
    loom_target_facts_t* out_facts) {
  (void)profile;
  (void)arena;
  out_facts->selector = LOOM_METAL_TARGET_KIND_APPLE9;
  return iree_ok_status();
}

static const loom_target_profile_type_t kProfileType = {
    .name = IREE_SVL("metal"),
    .storage_size = sizeof(loom_target_profile_t),
    .fact_type = &loom_metal_target_fact_type,
    .project_facts = loom_metal_profile_project_facts,
    .equal = loom_target_profile_equal_common,
};

static const loom_target_profile_t kApple9Profile = {
    .type = &kProfileType,
    .target_bundle = &loom_metal_low_target_bundle_apple9,
};

static iree_status_t loom_metal_select_profile(
    iree_string_view_t selector, const loom_target_profile_t** out_profile) {
  *out_profile = NULL;
  if (!iree_string_view_equal(selector, IREE_SV("apple9"))) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "unknown Metal target profile '%.*s'",
                            (int)selector.size, selector.data);
  }
  *out_profile = &kApple9Profile;
  return iree_ok_status();
}

static iree_status_t loom_metal_materialize_definition(
    loom_builder_t* builder, const loom_resolved_target_t* resolved_target,
    loom_symbol_ref_t symbol, loom_location_id_t location) {
  const loom_target_facts_t* facts = resolved_target->facts;
  static_assert(LOOM_TARGET_FACT_FIELD_COUNT_ == 31,
                "metal target flags reserve the first 31 bits for common "
                "target facts");
  static_assert(LOOM_METAL_TARGET_BUILD_FLAG_HAS_CODEGEN_FORMAT ==
                    (1u << LOOM_TARGET_FACT_FIELD_CODEGEN_FORMAT),
                "metal target flags must follow target fact ordinals");
  static_assert(LOOM_METAL_TARGET_BUILD_FLAG_HAS_CONTRACT_FEATURE_BITS ==
                    (1u << LOOM_TARGET_FACT_FIELD_CONTRACT_FEATURE_BITS),
                "metal target flags must follow target fact ordinals");

  const loom_metal_target_build_flags_t build_flags =
      (loom_metal_target_build_flags_t)facts->explicit_fields;
  loom_string_id_t export_symbol = LOOM_STRING_ID_INVALID;
  if (iree_any_bit_set(build_flags,
                       LOOM_METAL_TARGET_BUILD_FLAG_HAS_EXPORT_SYMBOL)) {
    IREE_RETURN_IF_ERROR(loom_builder_intern_string(
        builder, facts->storage.export_plan.export_symbol, &export_symbol));
  }
  loom_string_id_t contract_set_key = LOOM_STRING_ID_INVALID;
  if (iree_any_bit_set(build_flags,
                       LOOM_METAL_TARGET_BUILD_FLAG_HAS_CONTRACT_SET_KEY)) {
    IREE_RETURN_IF_ERROR(loom_builder_intern_string(
        builder, facts->storage.config.contract_set.spelling,
        &contract_set_key));
  }

  const loom_target_snapshot_t* snapshot = &facts->storage.snapshot;
  const loom_target_export_plan_t* export_plan = &facts->storage.export_plan;
  const loom_target_config_t* config = &facts->storage.config;
  loom_op_t* target_op = NULL;
  return loom_metal_target_build(
      builder, build_flags, (loom_metal_target_kind_t)facts->selector, symbol,
      snapshot->codegen_format, snapshot->artifact_format,
      snapshot->default_pointer_bitwidth, snapshot->index_bitwidth,
      snapshot->offset_bitwidth, snapshot->max_workgroup_size.x,
      snapshot->max_workgroup_size.y, snapshot->max_workgroup_size.z,
      snapshot->max_flat_workgroup_size, snapshot->max_workgroup_storage_bytes,
      snapshot->subgroup_size, snapshot->execution_unit_count,
      snapshot->max_grid_size.x, snapshot->max_grid_size.y,
      snapshot->max_grid_size.z, snapshot->max_flat_grid_size,
      snapshot->max_workgroup_count.x, snapshot->max_workgroup_count.y,
      snapshot->max_workgroup_count.z, snapshot->memory_spaces.generic,
      snapshot->memory_spaces.global, snapshot->memory_spaces.workgroup,
      snapshot->memory_spaces.constant, snapshot->memory_spaces.private_memory,
      snapshot->memory_spaces.host, snapshot->memory_spaces.descriptor,
      export_plan->abi_kind, export_symbol, export_plan->linkage,
      contract_set_key, config->contract_feature_bits, location, &target_op);
}

static iree_status_t loom_metal_build_low_licm(loom_builder_t* builder,
                                               void* user_data) {
  (void)user_data;
  loom_op_t* run_op = NULL;
  return loom_pass_ir_build_run(builder, 0, IREE_SV("low-licm"),
                                loom_named_attr_slice_empty(), &run_op);
}

static iree_status_t loom_metal_contribute_pipeline(
    const loom_target_pipeline_contribution_t* contribution) {
  if (contribution->phase ==
      LOOM_TARGET_PIPELINE_PHASE_SOURCE_EXECUTION_LOWERING) {
    return loom_pipeline_workgroup_build_pipeline(contribution->builder,
                                                  IREE_SV("metal"));
  }
  if (contribution->phase !=
      LOOM_TARGET_PIPELINE_PHASE_TARGET_LOW_PREPARATION) {
    return iree_ok_status();
  }
  // Apple's AIR backend fails on loop-invariant threadgroup addressing that
  // remains inside a loop also issuing simdgroup matrix operations.
  loom_named_attr_t family_attr = {0};
  loom_string_id_t family_value_id = 0;
  IREE_RETURN_IF_ERROR(loom_module_intern_string(
      contribution->builder->module, IREE_SV("family"), &family_attr.name_id));
  IREE_RETURN_IF_ERROR(loom_module_intern_string(
      contribution->builder->module, IREE_SV("metal"), &family_value_id));
  family_attr.value = loom_attr_string(family_value_id);
  loom_op_t* where_op = NULL;
  return loom_pass_ir_build_where(
      contribution->builder, LOOM_PASS_WHERE_BUILD_FLAG_HAS_ATTRS,
      IREE_SV("target"), loom_make_named_attr_slice(&family_attr, 1),
      loom_metal_build_low_licm, NULL, &where_op);
}

// Kernels are emitted as single AIR functions: semantic calls are inlined so
// every value keeps a direct SSA definition in the kernel body.
static loom_target_call_policy_t loom_metal_select_call_policy(
    const loom_resolved_target_t* resolved_target, const loom_module_t* module,
    loom_call_like_kind_t kind, loom_call_like_t call,
    loom_func_like_t callee) {
  (void)resolved_target;
  (void)module;
  (void)call;
  (void)callee;
  if (kind != LOOM_CALL_LIKE_KIND_SEMANTIC) {
    return LOOM_TARGET_CALL_POLICY_NO_RESOURCES |
           LOOM_TARGET_CALL_POLICY_NO_STORAGE;
  }
  return LOOM_TARGET_CALL_POLICY_REQUIRE_INLINE;
}

// AIR has no lane-permutation descriptor. Slices, concats and permutations
// project into retained packets where the shared shape rewrite can; the rest
// become lane extracts and vector construction once legalization is final.
static iree_status_t loom_metal_legalize_vector_structure(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  bool rewritten = false;
  IREE_RETURN_IF_ERROR(
      loom_vector_static_shape_rewrite_op(context, op, &rewritten));
  if (!rewritten && loom_vector_slice_isa(op) &&
      loom_vector_slice_offsets(op).count != 0) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_dynamic_slice(
        context, op, context->vector_packet_policy,
        /*consumer_materializer=*/NULL, &rewritten));
  }
  if (!rewritten && context->mode == LOOM_TARGET_LEGALIZATION_MODE_FINAL) {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_rewrite_op(
        context->pass, context->rewriter, op, &rewritten));
  }
  loom_target_legalizer_action_t action = LOOM_TARGET_LEGALIZER_ACTION_DEFER;
  if (rewritten) {
    action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  } else if (context->mode == LOOM_TARGET_LEGALIZATION_MODE_FINAL) {
    action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT;
  }
  *out_result = (loom_target_legalizer_result_t){.action = action};
  return iree_ok_status();
}

// AIR memory access covers 2, 3, 4, 8 and 16 lanes. Other dense loads and
// stores split into the packet policy's native widths; the shared scalar
// fallback handles any access that admits no exact split.
static iree_status_t loom_metal_legalize_vector_memory(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  const bool is_load = loom_vector_load_isa(op);
  const loom_type_t value_type = loom_module_value_type(
      context->module,
      is_load ? loom_vector_load_result(op) : loom_vector_store_value(op));
  bool rewritten = false;
  if (loom_type_rank(value_type) > 1) {
    IREE_RETURN_IF_ERROR(
        loom_vector_static_shape_memory_rewrite_op(context, op, &rewritten));
  }
  if (!rewritten && is_load &&
      (context->boundary_representation ==
           LOOM_TARGET_BOUNDARY_REPRESENTATION_PROJECTED ||
       context->mode == LOOM_TARGET_LEGALIZATION_MODE_FINAL)) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_load(
        context, op, context->vector_packet_policy, &rewritten));
  } else if (!rewritten && !is_load) {
    IREE_RETURN_IF_ERROR(loom_vector_packet_legalize_store(
        context, op, context->vector_packet_policy, &rewritten));
  }
  if (!rewritten && is_load &&
      context->mode == LOOM_TARGET_LEGALIZATION_MODE_FINAL) {
    IREE_RETURN_IF_ERROR(loom_vector_to_scalar_rewrite_op(
        context->pass, context->rewriter, op, &rewritten));
  }
  loom_target_legalizer_action_t action = LOOM_TARGET_LEGALIZER_ACTION_DEFER;
  if (rewritten) {
    action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  } else if (context->mode == LOOM_TARGET_LEGALIZATION_MODE_FINAL) {
    action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT;
  }
  *out_result = (loom_target_legalizer_result_t){.action = action};
  return iree_ok_status();
}

static const loom_target_legalizer_rule_t kLoomMetalLegalizerRules[] = {
    // SIMD-group lane exchanges have no i1 overloads; predicates travel as
    // i32 lanes.
    {
        .root_kind = LOOM_OP_KERNEL_SUBGROUP_SHUFFLE,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_I1,
        .legalize = loom_kernel_target_legalize_subgroup_predicate,
    },
    {
        .root_kind = LOOM_OP_KERNEL_SUBGROUP_BROADCAST,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_I1,
        .legalize = loom_kernel_target_legalize_subgroup_predicate,
    },
    {
        .root_kind = LOOM_OP_KERNEL_SUBGROUP_BROADCAST_FIRST,
        .first_operand_element_types = LOOM_SCALAR_TYPE_SET_I1,
        .legalize = loom_kernel_target_legalize_subgroup_predicate,
    },
    {
        .root_kind = LOOM_OP_VECTOR_LOAD,
        .legalize = loom_metal_legalize_vector_memory,
    },
    {
        .root_kind = LOOM_OP_VECTOR_STORE,
        .legalize = loom_metal_legalize_vector_memory,
    },
    {
        .root_kind = LOOM_OP_VECTOR_SLICE,
        .legalize = loom_metal_legalize_vector_structure,
    },
    {
        .root_kind = LOOM_OP_VECTOR_CONCAT,
        .legalize = loom_metal_legalize_vector_structure,
    },
    {
        .root_kind = LOOM_OP_VECTOR_TRANSPOSE,
        .legalize = loom_metal_legalize_vector_structure,
    },
    {
        .root_kind = LOOM_OP_VECTOR_SHUFFLE,
        .legalize = loom_metal_legalize_vector_structure,
    },
    {
        .root_kind = LOOM_OP_VECTOR_INTERLEAVE,
        .legalize = loom_metal_legalize_vector_structure,
    },
    {
        .root_kind = LOOM_OP_VECTOR_DEINTERLEAVE,
        .legalize = loom_metal_legalize_vector_structure,
    },
    {
        .root_kind = LOOM_OP_VECTOR_MMA,
        .legalize = loom_metal_legalize_wave32_mma,
    },
    {
        .root_kind = LOOM_OP_VECTOR_FRAGMENT,
        .legalize = loom_metal_legalize_wave32_fragment_memory,
    },
    {
        .root_kind = LOOM_OP_VECTOR_FRAGMENT_LOAD,
        .legalize = loom_metal_legalize_wave32_fragment_memory,
    },
    {
        .root_kind = LOOM_OP_VECTOR_FRAGMENT_STORE,
        .legalize = loom_metal_legalize_wave32_fragment_memory,
    },
};

static const loom_target_legalizer_provider_t kLoomMetalLegalizerProvider = {
    .name = IREE_SVL("metal"),
    .scope = {.target_stable_id = METAL_AIR_CORE_TARGET_ID},
    .strategy = LOOM_TARGET_LEGALIZER_STRATEGY_TARGET,
    .rules = kLoomMetalLegalizerRules,
    .rule_count = IREE_ARRAYSIZE(kLoomMetalLegalizerRules),
};

static const loom_target_legalizer_provider_t* const
    kLoomMetalLegalizerProviders[] = {
        &kLoomMetalLegalizerProvider,
};

static const loom_low_verify_provider_t* const kLoomMetalLowVerifyProviders[] =
    {
        &loom_metal_low_verify_provider,
};

const loom_target_provider_t loom_metal_target_provider = {
    .profile_type = &kProfileType,
    .select_profile = loom_metal_select_profile,
    .materialize_definition = loom_metal_materialize_definition,
    .select_call_policy = loom_metal_select_call_policy,
    .register_context = loom_metal_ops_register_dialect,
    .initialize_low_descriptor_registry =
        loom_metal_low_descriptor_registry_initialize,
    .initialize_low_lower_policy_registry =
        loom_metal_low_lower_policy_registry_initialize,
    .initialize_math_policy_registry =
        loom_metal_math_policy_registry_initialize,
    .legalizer_provider_list =
        {
            .count = IREE_ARRAYSIZE(kLoomMetalLegalizerProviders),
            .values = kLoomMetalLegalizerProviders,
        },
    .low_verify_provider_list =
        {
            .count = IREE_ARRAYSIZE(kLoomMetalLowVerifyProviders),
            .values = kLoomMetalLowVerifyProviders,
        },
    .contribute_pipeline = loom_metal_contribute_pipeline,
    .target_fact_type = &loom_metal_target_fact_type,
};

static const loom_target_provider_t* const kLoomMetalTargetProviders[] = {
    &loom_metal_target_provider,
};

const loom_target_provider_set_t loom_metal_target_provider_set = {
    .providers = kLoomMetalTargetProviders,
    .provider_count = IREE_ARRAYSIZE(kLoomMetalTargetProviders),
};
