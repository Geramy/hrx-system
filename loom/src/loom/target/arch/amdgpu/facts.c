// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/facts.h"

#include "loom/analysis/contract.h"
#include "loom/codegen/low/read_retention.h"
#include "loom/codegen/low/target_binding.h"
#include "loom/target/arch/amdgpu/matrix/contract.h"
#include "loom/target/arch/amdgpu/matrix/projection.h"
#include "loom/target/arch/amdgpu/target_info.h"
#include "loom/target/facts_builder.h"

const loom_amdgpu_processor_info_t*
loom_amdgpu_target_processor_from_resolved_target(
    const loom_low_resolved_target_t* target) {
  const loom_amdgpu_target_facts_t* target_facts =
      loom_amdgpu_target_facts_cast(target->target_facts);
  return target_facts != NULL ? loom_amdgpu_target_info_target_processor(
                                    target_facts->identity.target)
                              : NULL;
}

const loom_amdgpu_processor_properties_t*
loom_amdgpu_target_processor_properties_from_resolved_target(
    const loom_low_resolved_target_t* target) {
  const loom_amdgpu_target_facts_t* target_facts =
      loom_amdgpu_target_facts_cast(target->target_facts);
  return target_facts != NULL ? target_facts->properties.processor : NULL;
}

// EXEC reads do not replace the wave64 VALU lane-mask latch. Ordinary scalar
// sources, VCC, and M0 do, before the instruction publishes its new mask read.
static const iree_string_view_t loom_amdgpu_mask_reset_register_classes[] = {
    IREE_SVL("amdgpu.sgpr"),
    IREE_SVL("amdgpu.vcc"),
    IREE_SVL("amdgpu.m0"),
};

static const loom_low_read_retention_t loom_amdgpu_wave64_mask_retention = {
    .subgroup_size = 64,
    .register_class = IREE_SVL("amdgpu.sgpr"),
    .reader_classes = LOOM_LOW_INSTRUCTION_CLASS_FLAG_VECTOR_ALU,
    .writer_classes = LOOM_LOW_INSTRUCTION_CLASS_FLAG_SCALAR_ALU |
                      LOOM_LOW_INSTRUCTION_CLASS_FLAG_VECTOR_ALU,
    .retained_operand_role = LOOM_LOW_OPERAND_ROLE_PREDICATE,
    .reset_register_class_count =
        IREE_ARRAYSIZE(loom_amdgpu_mask_reset_register_classes),
    .reset_register_classes = loom_amdgpu_mask_reset_register_classes,
};

void loom_amdgpu_target_identity_initialize_with_features(
    const loom_amdgpu_target_info_t* target, const uint64_t* feature_words,
    uint16_t feature_word_count, loom_amdgpu_target_identity_t* out_identity) {
  loom_amdgpu_target_identity_initialize(target, out_identity);
  for (uint8_t stable_value = 0; stable_value < 32; ++stable_value) {
    const loom_amdgpu_target_id_feature_support_bit_t support_bit =
        (loom_amdgpu_target_id_feature_support_bit_t)(UINT32_C(1)
                                                      << stable_value);
    if (!iree_any_bit_set(LOOM_AMDGPU_TARGET_ID_FEATURE_SUPPORT_KNOWN_FLAGS,
                          support_bit)) {
      continue;
    }
    const iree_host_size_t word_index = stable_value / 64u;
    const uint64_t bit = UINT64_C(1) << (stable_value % 64u);
    const bool positive = word_index < feature_word_count &&
                          iree_any_bit_set(feature_words[word_index], bit);
    const bool negative =
        word_index < feature_word_count &&
        iree_any_bit_set(feature_words[feature_word_count + word_index], bit);
    if (!positive && !negative) {
      continue;
    }
    IREE_ASSERT(!(positive && negative));
    loom_amdgpu_target_feature_state_t* state =
        loom_amdgpu_amdhsa_feature_state_select(&out_identity->amdhsa_features,
                                                support_bit);
    IREE_ASSERT(state != NULL);
    *state = positive ? LOOM_AMDGPU_TARGET_FEATURE_ON
                      : LOOM_AMDGPU_TARGET_FEATURE_OFF;
  }
}

void loom_amdgpu_target_properties_resolve(
    const loom_amdgpu_target_identity_t* identity,
    const loom_target_bundle_t* common,
    loom_amdgpu_target_properties_t* out_properties) {
  IREE_ASSERT_ARGUMENT(identity);
  IREE_ASSERT_ARGUMENT(identity->target);
  IREE_ASSERT_ARGUMENT(common);
  IREE_ASSERT_ARGUMENT(out_properties);
  const loom_amdgpu_processor_info_t* processor =
      loom_amdgpu_target_info_target_processor(identity->target);
  IREE_ASSERT(processor != NULL);
  const loom_amdgpu_processor_properties_t* processor_properties =
      &processor->properties;
  *out_properties = (loom_amdgpu_target_properties_t){
      .target = identity->target,
      .processor = processor_properties,
      .common = common,
      .amdhsa_features = identity->amdhsa_features,
      .instruction_constraints = identity->target->instruction_constraints,
      .lds_bank_service_model_set_ordinal =
          identity->target->lds_bank_service_model_set_ordinal,
      .kernel_metadata_extensions =
          identity->target->kernel_metadata_extensions,
  };
}

static bool loom_amdgpu_target_facts_satisfy_identity_requirement(
    const loom_target_facts_t* effective_base,
    const loom_target_facts_t* requirement_base) {
  const loom_amdgpu_target_facts_t* effective =
      (const loom_amdgpu_target_facts_t*)effective_base;
  const loom_amdgpu_target_facts_t* requirement =
      (const loom_amdgpu_target_facts_t*)requirement_base;
  return loom_amdgpu_target_identity_satisfies_requirement(
      &effective->identity, &requirement->identity);
}

static bool loom_amdgpu_target_facts_satisfy_specialization_requirement(
    const loom_target_facts_t* effective_base,
    const loom_target_facts_t* requirement_base) {
  const loom_amdgpu_target_facts_t* effective =
      (const loom_amdgpu_target_facts_t*)effective_base;
  const loom_amdgpu_target_facts_t* requirement =
      (const loom_amdgpu_target_facts_t*)requirement_base;
  if (!loom_amdgpu_target_identity_satisfies_requirement(
          &effective->identity, &requirement->identity)) {
    return false;
  }

  // A processor may support more than one wavefront size. An unchosen mode
  // remains open to specialization; explicit or root-selected modes constrain
  // later requirements even when they equal the processor preference.
  loom_target_snapshot_t effective_snapshot = effective->base.storage.snapshot;
  loom_target_snapshot_t requirement_snapshot =
      requirement->base.storage.snapshot;
  if (requirement->subgroup_size_explicit) {
    const uint32_t required_subgroup_size = requirement_snapshot.subgroup_size;
    if (effective->subgroup_size_explicit &&
        effective_snapshot.subgroup_size != required_subgroup_size) {
      return false;
    }
    const loom_amdgpu_processor_properties_t* processor =
        effective->properties.processor;
    IREE_ASSERT(processor != NULL);
    if (!loom_amdgpu_processor_properties_support_wavefront_size(
            processor, required_subgroup_size)) {
      return false;
    }
    effective_snapshot.subgroup_size = required_subgroup_size;
  } else {
    requirement_snapshot.subgroup_size = 0;
  }

  // Processor refinement deliberately replaces a generic descriptor contract
  // with the exact processor contract. Only an explicit override constrains
  // the effective contract key.
  if (requirement->contract_set_explicit &&
      effective->base.storage.config.contract_set.stable_id !=
          requirement->base.storage.config.contract_set.stable_id) {
    return false;
  }

  // ABI and export facts belong to the function contract. Target
  // specialization compares representation, limits, memory spaces, and
  // required target feature bits.
  return loom_target_snapshot_satisfies_specialization_requirement(
             &effective_snapshot, &requirement_snapshot) &&
         iree_all_bits_set(
             effective->base.storage.config.contract_feature_bits,
             requirement->base.storage.config.contract_feature_bits);
}

static void loom_amdgpu_target_facts_rebind(loom_target_facts_t* base_facts) {
  loom_amdgpu_target_facts_t* facts = (loom_amdgpu_target_facts_t*)base_facts;
  loom_amdgpu_target_properties_resolve(
      &facts->identity, &facts->base.storage.bundle, &facts->properties);
  base_facts->read_retention =
      iree_any_bit_set(facts->properties.processor->features.scheduling,
                       LOOM_AMDGPU_PROCESSOR_SCHEDULING_VALU_MASK_WRITE_DEPCTR)
          ? &loom_amdgpu_wave64_mask_retention
          : NULL;
  facts->subgroup_size_explicit = loom_target_facts_field_is_explicit(
      &facts->base, LOOM_TARGET_FACT_FIELD_SUBGROUP_SIZE);
  facts->contract_set_explicit = loom_target_facts_field_is_explicit(
      &facts->base, LOOM_TARGET_FACT_FIELD_CONTRACT_SET_KEY);
}

void loom_amdgpu_target_facts_initialize(loom_amdgpu_target_facts_t* facts) {
  loom_amdgpu_target_facts_rebind(&facts->base);
  if (!facts->subgroup_size_explicit) {
    const loom_amdgpu_processor_wavefront_info_t* wavefront =
        &facts->properties.processor->wavefront;
    facts->base.storage.snapshot.subgroup_size =
        wavefront->supported_sizes ==
                loom_amdgpu_wavefront_size_flag(wavefront->default_size)
            ? wavefront->default_size
            : 0;
  }
}

static iree_status_t loom_amdgpu_target_facts_select_execution(
    const loom_target_facts_t* source, iree_arena_allocator_t* arena,
    const loom_target_facts_t** out_facts) {
  *out_facts = source;
  if (source->storage.snapshot.subgroup_size != 0) {
    return iree_ok_status();
  }
  loom_target_facts_t* selected = NULL;
  IREE_RETURN_IF_ERROR(
      loom_target_facts_builder_clone(source, arena, &selected));
  loom_amdgpu_target_facts_t* facts = (loom_amdgpu_target_facts_t*)selected;
  selected->storage.snapshot.subgroup_size =
      facts->properties.processor->wavefront.default_size;
  loom_target_fact_field_set_insert(&selected->explicit_fields,
                                    LOOM_TARGET_FACT_FIELD_SUBGROUP_SIZE);
  facts->subgroup_size_explicit = true;
  *out_facts = selected;
  return iree_ok_status();
}

static iree_string_view_t loom_amdgpu_target_facts_identity_name(
    const loom_target_facts_t* base_facts) {
  const loom_amdgpu_target_facts_t* facts =
      (const loom_amdgpu_target_facts_t*)base_facts;
  return facts->identity.target != NULL ? facts->identity.target->name
                                        : iree_string_view_empty();
}

static bool loom_amdgpu_matrix_mma_operand_from_query(
    loom_contract_operand_role_t role,
    loom_target_matrix_element_type_t element_type,
    loom_contract_operand_t* out_operand) {
  *out_operand = (loom_contract_operand_t){.role = role};
  out_operand->encoded.available_capability_flags =
      loom_contract_plain_fragment_available_capability_flags(role);
  return loom_contract_numeric_type_from_target_matrix_element_type(
      element_type, &out_operand->numeric_type);
}

// Builds the request that loom_contract_request_from_vector_mma_op produces
// for a plain dense vector.mma under the configuration of
// loom_amdgpu_matrix_target_configuration_initialize.
static bool loom_amdgpu_matrix_mma_request_from_query(
    const loom_target_matrix_mma_query_t* query, uint32_t wave_size,
    loom_contract_request_t* out_request) {
  loom_contract_request_initialize(out_request);
  out_request->kind = LOOM_CONTRACT_KIND_MATRIX_MULTIPLY;
  out_request->arithmetic = LOOM_CONTRACT_ARITHMETIC_MIXED_DOT;
  out_request->shape = (loom_contract_shape_t){
      .m = query->m,
      .n = query->n,
      .k = query->k,
      .block_count = 1,
  };
  out_request->k_group_size = 1;
  if (!loom_amdgpu_matrix_mma_operand_from_query(
          LOOM_CONTRACT_OPERAND_ROLE_LHS, query->lhs, &out_request->lhs) ||
      !loom_amdgpu_matrix_mma_operand_from_query(
          LOOM_CONTRACT_OPERAND_ROLE_RHS, query->rhs, &out_request->rhs) ||
      !loom_amdgpu_matrix_mma_operand_from_query(
          LOOM_CONTRACT_OPERAND_ROLE_ACCUMULATOR, query->accumulator,
          &out_request->accumulator) ||
      !loom_amdgpu_matrix_mma_operand_from_query(
          LOOM_CONTRACT_OPERAND_ROLE_RESULT, query->accumulator,
          &out_request->result)) {
    return false;
  }
  out_request->result.encoded.available_capability_flags |=
      LOOM_CONTRACT_CAPABILITY_CLAMP;
  out_request->fragment = (loom_contract_fragment_t){
      .atom_bits = LOOM_CONTRACT_FRAGMENT_SUBGROUP_LANE,
      .subgroup_size = (uint16_t)wave_size,
  };
  out_request->capability_class = LOOM_CONTRACT_CAPABILITY_CLASS_MATRIX;
  out_request->policy = LOOM_LOWERING_POLICY_TARGET_PRIMITIVE_REQUIRED;
  return true;
}

// Mirrors the descriptor selection and post-selection descriptor checks of
// loom_amdgpu_descriptor_matrix_query.
static bool loom_amdgpu_matrix_mma_is_native(
    const loom_target_matrix_mma_query_t* query,
    loom_amdgpu_matrix_feature_bits_t feature_bits, uint32_t wave_size) {
  loom_contract_request_t contract_request;
  if (!loom_amdgpu_matrix_mma_request_from_query(query, wave_size,
                                                 &contract_request)) {
    return false;
  }
  loom_amdgpu_matrix_contract_match_request_t match_request = {0};
  if (!loom_amdgpu_matrix_contract_match_request_from_contract(
          &contract_request, feature_bits, wave_size, &match_request,
          /*out_diagnostic=*/NULL)) {
    return false;
  }
  const loom_amdgpu_matrix_contract_descriptor_t* descriptor =
      loom_amdgpu_matrix_contract_select(&match_request,
                                         /*out_descriptor_ordinal=*/NULL,
                                         /*out_diagnostic=*/NULL);
  if (descriptor == NULL ||
      descriptor->low_descriptor_ref ==
          LOOM_AMDGPU_MATRIX_LOW_DESCRIPTOR_REF_NONE) {
    return false;
  }
  return !iree_any_bit_set(
             descriptor->source_requirement_flags,
             LOOM_AMDGPU_MATRIX_CONTRACT_SOURCE_REQUIREMENT_FRAGMENT_LAYOUT) ||
         loom_amdgpu_matrix_contract_descriptor_fragment_layout(descriptor) !=
             NULL;
}

static loom_target_condition_outcome_t
loom_amdgpu_target_facts_evaluate_matrix_mma(
    const loom_target_facts_t* base_facts,
    const loom_target_matrix_mma_query_t* query) {
  const loom_amdgpu_target_facts_t* facts =
      (const loom_amdgpu_target_facts_t*)base_facts;
  const loom_amdgpu_processor_properties_t* processor =
      facts->properties.processor;
  loom_amdgpu_matrix_feature_bits_t feature_bits = 0;
  (void)loom_amdgpu_matrix_feature_bits_from_profile(processor->features.matrix,
                                                     &feature_bits);

  // An unselected subgroup size leaves every supported wavefront size open.
  const uint32_t subgroup_size = base_facts->storage.snapshot.subgroup_size;
  const uint32_t candidate_sizes[] = {32, 64};
  bool any_native = false;
  bool any_emulated = false;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(candidate_sizes); ++i) {
    const uint32_t wave_size = candidate_sizes[i];
    if (subgroup_size != 0 ? wave_size != subgroup_size
                           : !iree_any_bit_set(
                                 processor->wavefront.supported_sizes,
                                 loom_amdgpu_wavefront_size_flag(wave_size))) {
      continue;
    }
    if (loom_amdgpu_matrix_mma_is_native(query, feature_bits, wave_size)) {
      any_native = true;
    } else {
      any_emulated = true;
    }
  }
  if (any_native && any_emulated) {
    return LOOM_TARGET_CONDITION_UNKNOWN;
  }
  if (any_native) {
    return LOOM_TARGET_CONDITION_MATCH;
  }
  // A generic code object proves only the features common to its members.
  return loom_amdgpu_target_info_is_generic(facts->properties.target)
             ? LOOM_TARGET_CONDITION_UNKNOWN
             : LOOM_TARGET_CONDITION_REJECT;
}

const loom_target_fact_type_t loom_amdgpu_target_fact_type = {
    .name = IREE_SVL("amdgpu"),
    .storage_size = sizeof(loom_amdgpu_target_facts_t),
    .satisfies_identity_requirement =
        loom_amdgpu_target_facts_satisfy_identity_requirement,
    .satisfies_specialization_requirement =
        loom_amdgpu_target_facts_satisfy_specialization_requirement,
    .rebind = loom_amdgpu_target_facts_rebind,
    .identity_name = loom_amdgpu_target_facts_identity_name,
    .select_execution = loom_amdgpu_target_facts_select_execution,
    .evaluate_matrix_mma = loom_amdgpu_target_facts_evaluate_matrix_mma,
};
