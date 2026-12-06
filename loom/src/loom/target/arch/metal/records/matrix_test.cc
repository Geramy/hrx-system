// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/records/matrix.h"

#include "iree/testing/gtest.h"
#include "loom/target/arch/metal/records/target_records.h"

namespace {

constexpr loom_target_matrix_element_type_t kF16 =
    LOOM_TARGET_MATRIX_ELEMENT_TYPE_F16;
constexpr loom_target_matrix_element_type_t kBF16 =
    LOOM_TARGET_MATRIX_ELEMENT_TYPE_BF16;
constexpr loom_target_matrix_element_type_t kF32 =
    LOOM_TARGET_MATRIX_ELEMENT_TYPE_F32;
constexpr loom_target_matrix_element_type_t kTF32 =
    LOOM_TARGET_MATRIX_ELEMENT_TYPE_TF32;
constexpr loom_target_matrix_element_type_t kI8 =
    LOOM_TARGET_MATRIX_ELEMENT_TYPE_I8;
constexpr loom_target_matrix_element_type_t kI32 =
    LOOM_TARGET_MATRIX_ELEMENT_TYPE_I32;

// Selector values of loom_metal_target_kind_t.
constexpr uint8_t kApple9 = 1;
constexpr uint8_t kApple10 = 2;

loom_target_condition_outcome_t EvaluateMixed(
    uint8_t selector, uint32_t m, uint32_t n, uint32_t k,
    loom_target_matrix_element_type_t lhs,
    loom_target_matrix_element_type_t rhs,
    loom_target_matrix_element_type_t accumulator) {
  loom_target_facts_t facts = {};
  facts.selector = selector;
  const loom_target_matrix_mma_query_t query = {
      .m = m,
      .n = n,
      .k = k,
      .lhs = lhs,
      .rhs = rhs,
      .accumulator = accumulator,
  };
  return loom_metal_target_facts_evaluate_matrix_mma(&facts, &query);
}

loom_target_condition_outcome_t Evaluate(
    uint8_t selector, uint32_t m, uint32_t n, uint32_t k,
    loom_target_matrix_element_type_t input,
    loom_target_matrix_element_type_t accumulator) {
  return EvaluateMixed(selector, m, n, k, input, input, accumulator);
}

TEST(MetalMatrixCapabilityTest, Apple10TensorOpsMatchLowerableShapes) {
  const uint32_t shapes[][3] = {{16, 32, 16}, {32, 16, 16}, {16, 16, 32},
                                {32, 32, 16}, {16, 32, 32}, {32, 16, 32},
                                {32, 32, 32}};
  const loom_target_matrix_element_type_t types[][2] = {
      {kF16, kF32},   {kBF16, kF32}, {kF16, kF16},
      {kBF16, kBF16}, {kTF32, kF32}, {kI8, kI32}};
  for (const auto& shape : shapes) {
    for (const auto& type : types) {
      EXPECT_EQ(
          Evaluate(kApple10, shape[0], shape[1], shape[2], type[0], type[1]),
          LOOM_TARGET_CONDITION_MATCH)
          << shape[0] << "x" << shape[1] << "x" << shape[2];
    }
  }
}

TEST(MetalMatrixCapabilityTest, TensorOpsMixFloatInputs) {
  const loom_target_matrix_element_type_t floats[] = {kF16, kBF16, kTF32};
  for (auto lhs : floats) {
    for (auto rhs : floats) {
      EXPECT_EQ(EvaluateMixed(kApple10, 16, 32, 32, lhs, rhs, kF32),
                LOOM_TARGET_CONDITION_MATCH);
      EXPECT_EQ(EvaluateMixed(kApple9, 16, 32, 32, lhs, rhs, kF32),
                LOOM_TARGET_CONDITION_REJECT);
      // The 16x16x16 and 8x8x8 simdgroup_matrix tiles take one input type.
      if (lhs != rhs) {
        EXPECT_EQ(EvaluateMixed(kApple10, 16, 16, 16, lhs, rhs, kF32),
                  LOOM_TARGET_CONDITION_REJECT);
        EXPECT_EQ(EvaluateMixed(kApple10, 8, 8, 8, lhs, rhs, kF32),
                  LOOM_TARGET_CONDITION_REJECT);
      }
    }
  }
  // 16-bit accumulators take only inputs of their own type, and integer inputs
  // do not mix with floating-point ones.
  EXPECT_EQ(EvaluateMixed(kApple10, 16, 32, 32, kTF32, kTF32, kF16),
            LOOM_TARGET_CONDITION_REJECT);
  EXPECT_EQ(EvaluateMixed(kApple10, 16, 32, 32, kBF16, kTF32, kBF16),
            LOOM_TARGET_CONDITION_REJECT);
  EXPECT_EQ(EvaluateMixed(kApple10, 16, 32, 32, kI8, kTF32, kF32),
            LOOM_TARGET_CONDITION_REJECT);
  EXPECT_EQ(EvaluateMixed(kApple10, 16, 32, 32, kTF32, kTF32, kTF32),
            LOOM_TARGET_CONDITION_REJECT);
}

TEST(MetalMatrixCapabilityTest, F32InputsNeverReachTensorOps) {
  // The neural accelerators truncate f32 inputs to 11 significand bits.
  const loom_target_matrix_element_type_t types[] = {kF16, kBF16, kF32, kTF32,
                                                     kI8,  kI32};
  for (uint32_t m : {8, 16, 32}) {
    for (uint32_t n : {8, 16, 32}) {
      for (uint32_t k : {8, 16, 32}) {
        for (auto other : types) {
          for (auto accumulator : types) {
            const bool is_simdgroup_matrix =
                m == 8 && n == 8 && k == 8 && other == kF32 &&
                accumulator == kF32;
            const loom_target_condition_outcome_t expected =
                is_simdgroup_matrix ? LOOM_TARGET_CONDITION_MATCH
                                    : LOOM_TARGET_CONDITION_REJECT;
            EXPECT_EQ(
                EvaluateMixed(kApple10, m, n, k, kF32, other, accumulator),
                expected);
            EXPECT_EQ(
                EvaluateMixed(kApple10, m, n, k, other, kF32, accumulator),
                expected);
          }
        }
      }
    }
  }
}

TEST(MetalMatrixCapabilityTest, WideTensorOpsNeedNeuralAccelerators) {
  // Each of these has an operand holding 32 elements per lane, which only the
  // wide metal.value carrier of family 10 holds.
  const uint32_t shapes[][3] = {
      {32, 32, 16}, {16, 32, 32}, {32, 16, 32}, {32, 32, 32}};
  for (const auto& shape : shapes) {
    EXPECT_EQ(Evaluate(kApple10, shape[0], shape[1], shape[2], kF16, kF32),
              LOOM_TARGET_CONDITION_MATCH)
        << shape[0] << "x" << shape[1] << "x" << shape[2];
    EXPECT_EQ(Evaluate(kApple9, shape[0], shape[1], shape[2], kF16, kF32),
              LOOM_TARGET_CONDITION_REJECT)
        << shape[0] << "x" << shape[1] << "x" << shape[2];
  }
}

TEST(MetalMatrixCapabilityTest, TensorOpsConfigCarriesTheDescriptorFeature) {
  // The wide lane rows gate on the tensor-operation descriptor's feature mask,
  // so only the family 10 config may carry it.
  EXPECT_EQ(loom_metal_low_target_bundle_apple10.config->contract_feature_bits,
            (uint64_t)LOOM_METAL_CONTRACT_FEATURE_TENSOR_OPS);
  EXPECT_EQ(loom_metal_low_target_bundle_apple9.config->contract_feature_bits,
            0u);
}

TEST(MetalMatrixCapabilityTest, Wave32TileRunsOnSimdgroupMatrix) {
  for (uint8_t selector : {kApple9, kApple10}) {
    EXPECT_EQ(Evaluate(selector, 16, 16, 16, kF16, kF32),
              LOOM_TARGET_CONDITION_MATCH);
    EXPECT_EQ(Evaluate(selector, 16, 16, 16, kBF16, kF32),
              LOOM_TARGET_CONDITION_MATCH);
    // The native tiles accumulate in f32 and convert 16-bit operands only.
    EXPECT_EQ(Evaluate(selector, 16, 16, 16, kF16, kF16),
              LOOM_TARGET_CONDITION_REJECT);
    EXPECT_EQ(Evaluate(selector, 16, 16, 16, kBF16, kBF16),
              LOOM_TARGET_CONDITION_REJECT);
    EXPECT_EQ(Evaluate(selector, 16, 16, 16, kF32, kF32),
              LOOM_TARGET_CONDITION_REJECT);
  }
}

TEST(MetalMatrixCapabilityTest, RejectsShapesWithoutNativeMultiplyAccumulate) {
  // Family 9 has no neural accelerators.
  EXPECT_EQ(Evaluate(kApple9, 16, 32, 16, kF16, kF32),
            LOOM_TARGET_CONDITION_REJECT);
  EXPECT_EQ(Evaluate(kApple9, 16, 32, 16, kTF32, kF32),
            LOOM_TARGET_CONDITION_REJECT);
  // simdgroup_matrix has no reduced-precision product.
  EXPECT_EQ(Evaluate(kApple10, 8, 8, 8, kTF32, kF32),
            LOOM_TARGET_CONDITION_REJECT);
  // i8 inputs accumulate only in i32, and only on the neural accelerators.
  EXPECT_EQ(Evaluate(kApple10, 32, 32, 32, kI8, kF32),
            LOOM_TARGET_CONDITION_REJECT);
  for (uint8_t selector : {kApple9, kApple10}) {
    EXPECT_EQ(Evaluate(selector, 16, 16, 16, kI8, kI32),
              LOOM_TARGET_CONDITION_REJECT);
    EXPECT_EQ(Evaluate(selector, 8, 8, 8, kI8, kI32),
              LOOM_TARGET_CONDITION_REJECT);
  }
  EXPECT_EQ(Evaluate(kApple9, 32, 32, 32, kI8, kI32),
            LOOM_TARGET_CONDITION_REJECT);
}

TEST(MetalMatrixCapabilityTest, SimdgroupMatrixFollowsItsTypeRule) {
  for (uint8_t selector : {kApple9, kApple10}) {
    EXPECT_EQ(Evaluate(selector, 8, 8, 8, kF16, kF32),
              LOOM_TARGET_CONDITION_MATCH);
    EXPECT_EQ(Evaluate(selector, 8, 8, 8, kF32, kF32),
              LOOM_TARGET_CONDITION_MATCH);
    EXPECT_EQ(Evaluate(selector, 8, 8, 8, kF16, kF16),
              LOOM_TARGET_CONDITION_MATCH);
    EXPECT_EQ(Evaluate(selector, 8, 8, 8, kBF16, kF32),
              LOOM_TARGET_CONDITION_MATCH);
    EXPECT_EQ(Evaluate(selector, 8, 8, 8, kBF16, kBF16),
              LOOM_TARGET_CONDITION_REJECT);
  }
}

TEST(MetalMatrixCapabilityTest, UnknownTargetRowIsUnknown) {
  EXPECT_EQ(Evaluate(0, 16, 32, 16, kF16, kF32), LOOM_TARGET_CONDITION_UNKNOWN);
  EXPECT_EQ(
      Evaluate((uint8_t)loom_metal_target_bundles.count, 8, 8, 8, kF16, kF32),
      LOOM_TARGET_CONDITION_UNKNOWN);
}

}  // namespace
