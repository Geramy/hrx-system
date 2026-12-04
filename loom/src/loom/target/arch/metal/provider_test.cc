// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/provider.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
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
