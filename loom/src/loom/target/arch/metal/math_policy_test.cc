// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/math_policy.h"

#include <utility>

#include "iree/testing/gtest.h"
#include "loom/ir/types.h"
#include "loom/target/arch/metal/records/target_records.h"
#include "loom/target/math_policy.h"
#include "loom/target/types.h"

namespace {

loom_target_math_policy_decision_t Query(loom_target_math_op_t operation,
                                         loom_scalar_type_t element, int lanes,
                                         loom_target_math_fastmath_flags_t flags) {
  loom_target_math_policy_registry_t registry = {};
  loom_metal_math_policy_registry_initialize(&registry);
  const auto* policy = loom_target_math_policy_registry_lookup(
      &registry, LOOM_METAL_AIR_CORE_STABLE_ID);
  EXPECT_NE(policy, nullptr);
  static const loom_target_config_t config = {};
  static const loom_target_bundle_t bundle = {.config = &config};
  const loom_target_math_query_t query = {
      .target_bundle = &bundle,
      .math_op = operation,
      .lane_domain = lanes ? LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR
                           : LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR,
      .value_type = lanes ? loom_type_shaped_1d(LOOM_TYPE_VECTOR, element,
                                                loom_dim_pack_static(lanes), 0)
                          : loom_type_scalar(element),
      .element_type = element,
      .fastmath_flags = flags,
  };
  loom_target_math_policy_decision_t decision = {};
  loom_target_math_policy_query(policy, &query, &decision);
  return decision;
}

TEST(MetalMathPolicyTest, TranscendentalsRequireApproximateFunctions) {
  for (auto operation :
       {LOOM_TARGET_MATH_OP_EXPF, LOOM_TARGET_MATH_OP_LOGF, LOOM_TARGET_MATH_OP_LOG2F,
        LOOM_TARGET_MATH_OP_SINF, LOOM_TARGET_MATH_OP_COSF,
        LOOM_TARGET_MATH_OP_TANHF}) {
    SCOPED_TRACE(operation);
    for (auto element : {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_F32}) {
      SCOPED_TRACE(element);
      for (int lanes : {0, 1, 4}) {
        SCOPED_TRACE(lanes);
        EXPECT_EQ(Query(operation, element, lanes,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)
                      .action,
                  LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
        EXPECT_EQ(Query(operation, element, lanes,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                      .action,
                  LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
      }
    }
  }
}

TEST(MetalMathPolicyTest, StrictF32Exp2UsesPreciseLibrary) {
  for (int lanes : {0, 1, 4}) {
    SCOPED_TRACE(lanes);
    EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_EXP2F, LOOM_SCALAR_TYPE_F32, lanes,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                  .action,
              LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
    EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_EXP2F, LOOM_SCALAR_TYPE_F32, lanes,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)
                  .action,
              LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
    EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_EXP2F, LOOM_SCALAR_TYPE_F16, lanes,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)
                  .action,
              LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
    // AIR has no precise half exp2; strict f16 still needs afn.
    EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_EXP2F, LOOM_SCALAR_TYPE_F16, lanes,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                  .action,
              LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
  }
}

TEST(MetalMathPolicyTest, ArithmeticIsNativeAndBfloatWidens) {
  for (auto operation : {LOOM_TARGET_MATH_OP_ADDF, LOOM_TARGET_MATH_OP_MULF,
                         LOOM_TARGET_MATH_OP_DIVF}) {
    SCOPED_TRACE(operation);
    for (auto element : {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_F32}) {
      EXPECT_EQ(Query(operation, element, 0, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                    .action,
                LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
    }
    const auto decision = Query(operation, LOOM_SCALAR_TYPE_BF16, 4,
                                LOOM_TARGET_MATH_FASTMATH_FLAG_NONE);
    EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
    EXPECT_EQ(decision.recipe, LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND);
  }
}

TEST(MetalMathPolicyTest, StrictRootsUseExactRecipes) {
  const auto sqrt_decision = Query(LOOM_TARGET_MATH_OP_SQRTF,
                                   LOOM_SCALAR_TYPE_F32, 0,
                                   LOOM_TARGET_MATH_FASTMATH_FLAG_NONE);
  EXPECT_EQ(sqrt_decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
  EXPECT_EQ(sqrt_decision.recipe,
            LOOM_TARGET_MATH_RECIPE_SQRT_FMA_CORRECTION_F32);
  const auto rsqrt_decision = Query(LOOM_TARGET_MATH_OP_RSQRTF,
                                    LOOM_SCALAR_TYPE_F32, 4,
                                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE);
  EXPECT_EQ(rsqrt_decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
  EXPECT_EQ(rsqrt_decision.recipe, LOOM_TARGET_MATH_RECIPE_RSQRT_SQRT_DIV);
  EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_SQRTF, LOOM_SCALAR_TYPE_F32, 0,
                  LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)
                .action,
            LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
}

TEST(MetalMathPolicyTest, TurnsTrigExpandsOnlyWithApproximateFunctions) {
  const std::pair<loom_target_math_op_t, loom_target_math_recipe_t> cases[] = {
      {LOOM_TARGET_MATH_OP_SINTURNSF,
       LOOM_TARGET_MATH_RECIPE_APPROXIMATE_SIN_TURNS_F32},
      {LOOM_TARGET_MATH_OP_COSTURNSF,
       LOOM_TARGET_MATH_RECIPE_APPROXIMATE_COS_TURNS_F32},
  };
  for (const auto& [operation, recipe] : cases) {
    SCOPED_TRACE(operation);
    for (int lanes : {0, 1, 4}) {
      SCOPED_TRACE(lanes);
      const auto decision = Query(operation, LOOM_SCALAR_TYPE_F32, lanes,
                                  LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
      EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
      EXPECT_EQ(decision.recipe, recipe);
      EXPECT_EQ(Query(operation, LOOM_SCALAR_TYPE_F32, lanes,
                      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                    .action,
                LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
    }
  }
}

TEST(MetalMathPolicyTest, ContractionFusesNativeFloatsUpToCarrierWidth) {
  loom_target_math_policy_registry_t registry = {};
  loom_metal_math_policy_registry_initialize(&registry);
  const auto* policy = loom_target_math_policy_registry_lookup(
      &registry, LOOM_METAL_AIR_CORE_STABLE_ID);
  ASSERT_NE(policy, nullptr);
  static const loom_target_config_t config = {};
  static const loom_target_bundle_t bundle = {.config = &config};
  for (auto element :
       {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_BF16, LOOM_SCALAR_TYPE_F32}) {
    SCOPED_TRACE(element);
    const bool native = element != LOOM_SCALAR_TYPE_BF16;
    EXPECT_EQ(loom_target_math_policy_prefers_fma(policy, &bundle,
                                                  loom_type_scalar(element), 0),
              native);
    for (int lanes = 1; lanes <= 17; ++lanes) {
      SCOPED_TRACE(lanes);
      const loom_type_t type = loom_type_shaped_1d(
          LOOM_TYPE_VECTOR, element, loom_dim_pack_static(lanes), 0);
      EXPECT_EQ(loom_target_math_policy_prefers_fma(policy, &bundle, type, 0),
                native && lanes >= 2 && lanes <= 16);
    }
    const loom_type_t rank_two =
        loom_type_shaped_2d(LOOM_TYPE_VECTOR, element, loom_dim_pack_static(2),
                            loom_dim_pack_static(2), 0);
    EXPECT_FALSE(
        loom_target_math_policy_prefers_fma(policy, &bundle, rank_two, 0));
  }
}

}  // namespace
