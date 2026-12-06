// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The AMDGPU answer to target-neutral matrix capability requirements must equal
// what source lowering accepts for a plain vector.mma of the same tile.

#include <cstdio>
#include <string>

#include "iree/testing/gtest.h"
#include "loom/analysis/contract.h"
#include "loom/target/arch/amdgpu/facts.h"
#include "loom/target/arch/amdgpu/lower/matrix.h"
#include "loom/target/arch/amdgpu/matrix/contract.h"
#include "loom/target/arch/amdgpu/target_info_defs.h"

namespace {

::testing::AssertionResult InitializeFacts(
    const char* target_name, uint32_t wave_size,
    loom_amdgpu_target_facts_t* out_facts) {
  *out_facts = {};
  out_facts->base.fact_type = &loom_amdgpu_target_fact_type;
  const loom_amdgpu_target_info_t* target =
      loom_amdgpu_target_info_find_target(iree_make_cstring_view(target_name));
  if (target == nullptr) {
    return ::testing::AssertionFailure() << "unknown target " << target_name;
  }
  loom_amdgpu_target_identity_initialize(target, &out_facts->identity);
  if (wave_size != 0) {
    out_facts->base.storage.snapshot.subgroup_size = wave_size;
    loom_target_fact_field_set_insert(&out_facts->base.explicit_fields,
                                      LOOM_TARGET_FACT_FIELD_SUBGROUP_SIZE);
  }
  loom_target_bundle_storage_rebind(&out_facts->base.storage);
  loom_amdgpu_target_facts_initialize(out_facts);
  return ::testing::AssertionSuccess();
}

loom_target_condition_outcome_t Evaluate(
    const loom_amdgpu_target_facts_t& facts,
    const loom_target_matrix_mma_query_t& query) {
  return facts.base.fact_type->evaluate_matrix_mma(&facts.base, &query);
}

loom_target_matrix_mma_query_t Query(
    uint32_t m, uint32_t n, uint32_t k, loom_target_matrix_element_type_t lhs,
    loom_target_matrix_element_type_t rhs,
    loom_target_matrix_element_type_t accumulator) {
  return loom_target_matrix_mma_query_t{
      .m = m, .n = n, .k = k, .lhs = lhs, .rhs = rhs, .accumulator = accumulator};
}

bool ElementTypeFromAmdgpu(loom_amdgpu_matrix_numeric_type_t numeric_type,
                           loom_target_matrix_element_type_t* out_type) {
  switch (numeric_type) {
    case LOOM_AMDGPU_MATRIX_NUMERIC_F16:
      *out_type = LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16;
      return true;
    case LOOM_AMDGPU_MATRIX_NUMERIC_BF16:
      *out_type = LOOM_TARGET_MATRIX_ELEMENT_TYPE_BF16;
      return true;
    case LOOM_AMDGPU_MATRIX_NUMERIC_F32:
      *out_type = LOOM_TARGET_MATRIX_ELEMENT_TYPE_F32;
      return true;
    case LOOM_AMDGPU_MATRIX_NUMERIC_F64:
      *out_type = LOOM_TARGET_MATRIX_ELEMENT_TYPE_F64;
      return true;
    case LOOM_AMDGPU_MATRIX_NUMERIC_I8:
      *out_type = LOOM_TARGET_MATRIX_ELEMENT_TYPE_I8;
      return true;
    case LOOM_AMDGPU_MATRIX_NUMERIC_I32:
      *out_type = LOOM_TARGET_MATRIX_ELEMENT_TYPE_I32;
      return true;
    case LOOM_AMDGPU_MATRIX_NUMERIC_XF32:
      *out_type = LOOM_TARGET_MATRIX_ELEMENT_TYPE_TF32;
      return true;
    default:
      return false;
  }
}

// The request loom_contract_request_from_vector_mma_op builds for a plain
// dense vector.mma of |query|, built independently of the hook under test.
loom_contract_operand_t PlainOperand(loom_contract_operand_role_t role,
                                     loom_target_matrix_element_type_t type) {
  loom_contract_operand_t operand = {};
  operand.role = role;
  EXPECT_TRUE(loom_contract_numeric_type_from_target_matrix_element_type(
      type, &operand.numeric_type));
  operand.encoded.available_capability_flags =
      loom_contract_plain_fragment_available_capability_flags(role);
  return operand;
}

loom_contract_request_t PlainVectorMmaRequest(
    const loom_target_matrix_mma_query_t& query,
    const loom_amdgpu_matrix_target_configuration_t& configuration) {
  loom_contract_request_t request = {};
  loom_contract_request_initialize(&request);
  request.kind = LOOM_CONTRACT_KIND_MATRIX_MULTIPLY;
  request.arithmetic = LOOM_CONTRACT_ARITHMETIC_MIXED_DOT;
  request.shape = {.m = query.m, .n = query.n, .k = query.k, .block_count = 1};
  request.k_group_size = configuration.options.k_group_size;
  request.lhs = PlainOperand(LOOM_CONTRACT_OPERAND_ROLE_LHS, query.lhs);
  request.rhs = PlainOperand(LOOM_CONTRACT_OPERAND_ROLE_RHS, query.rhs);
  request.accumulator =
      PlainOperand(LOOM_CONTRACT_OPERAND_ROLE_ACCUMULATOR, query.accumulator);
  request.result =
      PlainOperand(LOOM_CONTRACT_OPERAND_ROLE_RESULT, query.accumulator);
  request.result.encoded.available_capability_flags |=
      LOOM_CONTRACT_CAPABILITY_CLAMP;
  request.fragment = configuration.options.fragment;
  request.capability_class = configuration.options.capability_class;
  request.policy = configuration.options.policy;
  return request;
}

// Selection plus the descriptor checks loom_amdgpu_descriptor_matrix_query
// applies before reporting a legal native primitive.
bool LoweringAccepts(
    const loom_amdgpu_target_facts_t& facts,
    const loom_target_matrix_mma_query_t& query,
    const loom_amdgpu_matrix_contract_descriptor_t** out_descriptor) {
  loom_amdgpu_matrix_target_configuration_t configuration = {};
  loom_amdgpu_matrix_target_configuration_initialize(
      &facts, &facts.base.storage.bundle, &configuration);
  const loom_contract_request_t request =
      PlainVectorMmaRequest(query, configuration);
  *out_descriptor = nullptr;
  if (!loom_amdgpu_matrix_select_contract(&request, &configuration,
                                          out_descriptor, nullptr, nullptr,
                                          nullptr)) {
    return false;
  }
  const loom_amdgpu_matrix_contract_descriptor_t* descriptor = *out_descriptor;
  if (descriptor->low_descriptor_ref ==
      LOOM_AMDGPU_MATRIX_LOW_DESCRIPTOR_REF_NONE) {
    return false;
  }
  return !iree_any_bit_set(
             descriptor->source_requirement_flags,
             LOOM_AMDGPU_MATRIX_CONTRACT_SOURCE_REQUIREMENT_FRAGMENT_LAYOUT) ||
         loom_amdgpu_matrix_contract_descriptor_fragment_layout(descriptor) !=
             nullptr;
}

TEST(AmdgpuMatrixCapabilityTest, EveryRepresentableRowAgreesWithLowering) {
  static const char* const kTargets[] = {
      "gfx90a", "gfx942", "gfx950",
      "gfx1100", "gfx1151", "gfx1201", "gfx1250",
  };
  for (const char* target_name : kTargets) {
    for (uint32_t wave_size : {32u, 64u}) {
      loom_amdgpu_target_facts_t facts;
      ASSERT_TRUE(InitializeFacts(target_name, wave_size, &facts));
      if (!iree_any_bit_set(
              facts.properties.processor->wavefront.supported_sizes,
              loom_amdgpu_wavefront_size_flag(wave_size))) {
        continue;
      }
      iree_host_size_t row_count = 0;
      iree_host_size_t match_count = 0;
      for (iree_host_size_t i = 0;
           i < loom_amdgpu_matrix_contract_descriptor_count(); ++i) {
        const loom_amdgpu_matrix_contract_descriptor_t* row =
            loom_amdgpu_matrix_contract_descriptor_at(i);
        loom_target_matrix_element_type_t lhs, rhs, accumulator, result;
        if (row->tile_shape.block_count != 1 ||
            row->scale_kind != LOOM_AMDGPU_MATRIX_SCALE_NONE ||
            !ElementTypeFromAmdgpu(row->lhs_payload.numeric_type, &lhs) ||
            !ElementTypeFromAmdgpu(row->rhs_payload.numeric_type, &rhs) ||
            !ElementTypeFromAmdgpu(row->accumulator_payload.numeric_type,
                                   &accumulator) ||
            !ElementTypeFromAmdgpu(row->result_payload.numeric_type,
                                   &result) ||
            accumulator != result) {
          continue;
        }
        ++row_count;
        const loom_target_matrix_mma_query_t query =
            Query(row->tile_shape.result_row_count,
                  row->tile_shape.result_column_count,
                  row->tile_shape.reduction_count, lhs, rhs, accumulator);
        SCOPED_TRACE(::testing::Message()
                     << target_name << " wave" << wave_size << " "
                     << std::string(
                            loom_amdgpu_matrix_contract_descriptor_name(row)
                                .data,
                            loom_amdgpu_matrix_contract_descriptor_name(row)
                                .size));
        const loom_target_condition_outcome_t outcome = Evaluate(facts, query);
        const loom_amdgpu_matrix_contract_descriptor_t* selected = nullptr;
        const bool accepted = LoweringAccepts(facts, query, &selected);
        EXPECT_NE(outcome, LOOM_TARGET_CONDITION_UNKNOWN);
        EXPECT_EQ(outcome == LOOM_TARGET_CONDITION_MATCH, accepted);
        if (!accepted) {
          continue;
        }
        ++match_count;
        EXPECT_EQ(selected->tile_shape.result_row_count, query.m);
        EXPECT_EQ(selected->tile_shape.result_column_count, query.n);
        EXPECT_EQ(selected->tile_shape.reduction_count, query.k);
        EXPECT_EQ(selected->scale_kind, LOOM_AMDGPU_MATRIX_SCALE_NONE);
      }
      std::printf("%s wave%u: %zu representable rows, %zu native\n",
                  target_name, wave_size, (size_t)row_count,
                  (size_t)match_count);
    }
  }
}

TEST(AmdgpuMatrixCapabilityTest, AnswersWave32Wmma) {
  const loom_target_matrix_mma_query_t wmma =
      Query(16, 16, 16, LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16,
            LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16,
            LOOM_TARGET_MATRIX_ELEMENT_TYPE_F32);
  const loom_target_matrix_mma_query_t neural_accelerator_tile =
      Query(16, 32, 16, LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16,
            LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16,
            LOOM_TARGET_MATRIX_ELEMENT_TYPE_F32);
  for (const char* target_name : {"gfx1151", "gfx1201"}) {
    loom_amdgpu_target_facts_t facts;
    ASSERT_TRUE(InitializeFacts(target_name, 32, &facts));
    EXPECT_EQ(Evaluate(facts, wmma), LOOM_TARGET_CONDITION_MATCH)
        << target_name;
    EXPECT_EQ(Evaluate(facts, neural_accelerator_tile),
              LOOM_TARGET_CONDITION_REJECT)
        << target_name;
  }
}

TEST(AmdgpuMatrixCapabilityTest, UnselectedSubgroupSizeConsidersEveryMode) {
  loom_amdgpu_target_facts_t facts;
  ASSERT_TRUE(InitializeFacts("gfx1151", 0, &facts));
  ASSERT_EQ(facts.base.storage.snapshot.subgroup_size, 0u);
  EXPECT_EQ(Evaluate(facts, Query(16, 16, 16,
                                  LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16,
                                  LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16,
                                  LOOM_TARGET_MATRIX_ELEMENT_TYPE_F32)),
            LOOM_TARGET_CONDITION_MATCH);
  EXPECT_EQ(Evaluate(facts, Query(32, 32, 8,
                                  LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16,
                                  LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16,
                                  LOOM_TARGET_MATRIX_ELEMENT_TYPE_F32)),
            LOOM_TARGET_CONDITION_REJECT);
}

TEST(AmdgpuMatrixCapabilityTest, GenericProcessorLeavesMissingFeaturesUnknown) {
  loom_amdgpu_target_facts_t facts;
  ASSERT_TRUE(InitializeFacts("gfx11-generic", 32, &facts));
  EXPECT_EQ(Evaluate(facts, Query(16, 16, 16,
                                  LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16,
                                  LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16,
                                  LOOM_TARGET_MATRIX_ELEMENT_TYPE_F32)),
            LOOM_TARGET_CONDITION_MATCH);
  EXPECT_EQ(Evaluate(facts, Query(32, 32, 8,
                                  LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16,
                                  LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16,
                                  LOOM_TARGET_MATRIX_ELEMENT_TYPE_F32)),
            LOOM_TARGET_CONDITION_UNKNOWN);
}

}  // namespace
