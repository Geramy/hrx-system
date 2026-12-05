// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/facts.h"

#include "iree/testing/gtest.h"
#include "loom/target/arch/metal/ops/ops.h"
#include "loom/target/arch/metal/records/target_records.h"

namespace {

loom_target_facts_t RowFacts(loom_metal_target_kind_t kind) {
  const loom_target_bundle_t* bundle =
      loom_metal_target_bundles.values[(uint32_t)kind];
  loom_target_facts_t facts = {};
  facts.fact_type = &loom_metal_target_fact_type;
  facts.selector = (uint8_t)kind;
  facts.storage.snapshot = *bundle->snapshot;
  facts.storage.export_plan = *bundle->export_plan;
  facts.storage.config = *bundle->config;
  facts.storage.bundle = *bundle;
  return facts;
}

TEST(MetalTargetFactsTest, NewerFamilySatisfiesOlderFamilyRecord) {
  const loom_target_facts_t apple9 = RowFacts(LOOM_METAL_TARGET_KIND_APPLE9);
  const loom_target_facts_t apple10 = RowFacts(LOOM_METAL_TARGET_KIND_APPLE10);
  EXPECT_TRUE(
      loom_target_facts_satisfy_specialization_requirement(&apple10, &apple9));
  EXPECT_TRUE(
      loom_target_facts_satisfy_identity_requirement(&apple10, &apple9));
}

TEST(MetalTargetFactsTest, OlderFamilyRejectsNewerFamilyRecord) {
  const loom_target_facts_t apple9 = RowFacts(LOOM_METAL_TARGET_KIND_APPLE9);
  const loom_target_facts_t apple10 = RowFacts(LOOM_METAL_TARGET_KIND_APPLE10);
  EXPECT_FALSE(
      loom_target_facts_satisfy_specialization_requirement(&apple9, &apple10));
  EXPECT_FALSE(
      loom_target_facts_satisfy_identity_requirement(&apple9, &apple10));
}

TEST(MetalTargetFactsTest, EveryRowSatisfiesItsOwnRecord) {
  for (loom_metal_target_kind_t kind :
       {LOOM_METAL_TARGET_KIND_APPLE9, LOOM_METAL_TARGET_KIND_APPLE10}) {
    const loom_target_facts_t effective = RowFacts(kind);
    const loom_target_facts_t requirement = RowFacts(kind);
    EXPECT_TRUE(loom_target_facts_satisfy_specialization_requirement(
        &effective, &requirement));
    EXPECT_TRUE(loom_target_facts_satisfy_identity_requirement(&effective,
                                                               &requirement));
  }
}

TEST(MetalTargetFactsTest, FamilyRelationStillChecksCommonLimits) {
  const loom_target_facts_t apple10 = RowFacts(LOOM_METAL_TARGET_KIND_APPLE10);
  loom_target_facts_t apple9 = RowFacts(LOOM_METAL_TARGET_KIND_APPLE9);
  apple9.storage.snapshot.max_flat_workgroup_size =
      apple10.storage.snapshot.max_flat_workgroup_size * 2;
  EXPECT_FALSE(
      loom_target_facts_satisfy_specialization_requirement(&apple10, &apple9));
}

TEST(MetalTargetFactsTest, UnknownRowsSatisfyNothing) {
  EXPECT_FALSE(loom_metal_target_kind_satisfies(0, 0));
  EXPECT_FALSE(loom_metal_target_kind_satisfies(LOOM_METAL_TARGET_KIND_APPLE10,
                                                LOOM_METAL_TARGET_KIND_COUNT_));
  EXPECT_FALSE(loom_metal_target_kind_satisfies(LOOM_METAL_TARGET_KIND_COUNT_,
                                                LOOM_METAL_TARGET_KIND_APPLE9));
}

}  // namespace
