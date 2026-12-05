// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/provider.h"

#include <cstring>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/target/arch/metal/ops/ops.h"
#include "loom/target/facts.h"
#include "loom/target/profile.h"

namespace loom {
namespace {

TEST(MetalProviderTest, SelectsApple9Profile) {
  const loom_target_profile_t* selected = nullptr;
  IREE_ASSERT_OK(
      loom_metal_target_provider.select_profile(IREE_SV("apple9"), &selected));
  ASSERT_NE(selected, nullptr);
  auto copy = *selected;
  EXPECT_TRUE(loom_target_profile_equal(selected, &copy));
  copy.explicit_fields ^= UINT64_C(1) << LOOM_TARGET_FACT_FIELD_INDEX_BITWIDTH;
  EXPECT_FALSE(loom_target_profile_equal(selected, &copy));
}

// Refinement (e.g. a deployment execution-unit count) copies the profile
// storage and replaces its bundle with a modified copy; the target row must
// survive it.
static uint8_t ProjectedSelectorAfterBundleCopy(const char* name) {
  const loom_target_profile_t* selected = nullptr;
  IREE_EXPECT_OK(loom_metal_target_provider.select_profile(
      iree_make_cstring_view(name), &selected));
  if (selected == nullptr) {
    return 0;
  }
  std::vector<uint8_t> storage(selected->type->storage_size);
  std::memcpy(storage.data(), selected, storage.size());
  loom_target_bundle_t bundle = *selected->target_bundle;
  loom_target_snapshot_t snapshot = *bundle.snapshot;
  snapshot.execution_unit_count = 40;
  bundle.snapshot = &snapshot;
  auto* refined = reinterpret_cast<loom_target_profile_t*>(storage.data());
  refined->target_bundle = &bundle;
  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &block_pool);
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool, &arena);
  loom_target_facts_t* facts = nullptr;
  IREE_EXPECT_OK(loom_target_profile_project_facts(refined, &arena, &facts));
  const uint8_t selector = facts ? facts->selector : 0;
  iree_arena_deinitialize(&arena);
  iree_arena_block_pool_deinitialize(&block_pool);
  return selector;
}

TEST(MetalProviderTest, TargetRowSurvivesBundleCopy) {
  EXPECT_EQ(ProjectedSelectorAfterBundleCopy("apple9"),
            LOOM_METAL_TARGET_KIND_APPLE9);
  EXPECT_EQ(ProjectedSelectorAfterBundleCopy("apple10"),
            LOOM_METAL_TARGET_KIND_APPLE10);
}

TEST(MetalProviderTest, RejectsUnknownProfile) {
  const loom_target_profile_t* selected = nullptr;
  iree_status_t status =
      loom_metal_target_provider.select_profile(IREE_SV("apple1"), &selected);
  EXPECT_TRUE(iree_status_is_not_found(status));
  iree_status_ignore(status);
  EXPECT_EQ(selected, nullptr);
}

}  // namespace
}  // namespace loom
