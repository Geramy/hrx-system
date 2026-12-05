// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loomc/target/metal/iree_hal.h"

#include <string>
#include <vector>

#include "iree/hal/api.h"
#include "iree/hal/utils/device_spec_builder.h"
#include "iree/testing/gtest.h"
#include "loom/target/arch/metal/provider.h"
#include "loom/target/profile.h"
#include "loom/target/provider.h"
#include "loom/target/types.h"
#include "loomc/interop.h"
#include "loomc/result.h"
#include "loomc/target.h"
#include "test/util.h"

namespace {

using loomc::testing::HandlePtr;

using DeviceSpecPtr =
    HandlePtr<iree_hal_device_spec_t, iree_hal_device_spec_release>;
using ResultPtr = HandlePtr<loomc_result_t, loomc_result_release>;
using TargetEnvironmentPtr =
    HandlePtr<loomc_target_environment_t, loomc_target_environment_release>;
using TargetProfilePtr =
    HandlePtr<loomc_target_profile_t, loomc_target_profile_release>;

typedef struct FakeHalDevice {
  // HAL resource header used by device vtable dispatch.
  iree_hal_resource_t resource;
  // Immutable device facts borrowed from the test.
  const iree_hal_device_spec_t* device_spec;
} FakeHalDevice;

static const iree_hal_device_spec_t* FakeHalDeviceSpec(
    iree_hal_device_t* base_device) {
  return reinterpret_cast<FakeHalDevice*>(base_device)->device_spec;
}

static iree_hal_device_vtable_t MakeFakeHalDeviceVtable() {
  iree_hal_device_vtable_t vtable = {.device_spec = FakeHalDeviceSpec};
  return vtable;
}

static const iree_hal_device_vtable_t kFakeHalDeviceVtable =
    MakeFakeHalDeviceVtable();

// Builds the spec the Metal driver publishes: the generic metallib target and,
// when |exact_key| is non-empty, the exact Apple GPU family target.
static DeviceSpecPtr CreateMetalDeviceSpec(iree_string_view_t exact_key) {
  iree_hal_device_spec_builder_t builder;
  iree_hal_device_spec_builder_initialize(iree_allocator_system(), &builder);
  iree_status_t status = iree_ok_status();
  if (!iree_string_view_is_empty(exact_key)) {
    const iree_hal_executable_target_t exact = {
        .family = IREE_SV("metal"),
        .target_key = exact_key,
        .kind = IREE_HAL_EXECUTABLE_TARGET_KIND_EXACT,
        .priority = 100,
        .physical_device_affinity = 1,
        .flags = IREE_HAL_EXECUTABLE_TARGET_FLAG_NONE,
    };
    status =
        iree_hal_device_spec_builder_add_executable_target(&builder, &exact);
  }
  const iree_hal_executable_target_t generic = {
      .family = IREE_SV("metal"),
      .target_key = IREE_SV("air2.8+bda"),
      .kind = IREE_HAL_EXECUTABLE_TARGET_KIND_GENERIC,
      .priority = 50,
      .physical_device_affinity = 1,
      .flags = IREE_HAL_EXECUTABLE_TARGET_FLAG_NONE,
  };
  if (iree_status_is_ok(status)) {
    status =
        iree_hal_device_spec_builder_add_executable_target(&builder, &generic);
  }
  iree_hal_device_spec_t* device_spec = nullptr;
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_spec_builder_finalize(&builder, &device_spec);
  }
  iree_hal_device_spec_builder_deinitialize(&builder);
  IREE_EXPECT_OK(status);
  return DeviceSpecPtr(device_spec);
}

static TargetEnvironmentPtr CreateMetalTargetEnvironment() {
  static const loom_target_provider_t* const kProviders[] = {
      &loom_metal_target_provider,
  };
  static const loom_target_provider_set_t kProviderSet = {
      .providers = kProviders,
      .provider_count = IREE_ARRAYSIZE(kProviders),
  };
  loomc_target_environment_t* target_environment = nullptr;
  LOOMC_EXPECT_OK(loomc_target_environment_create_from_provider_set(
      &kProviderSet, loomc_allocator_system(), &target_environment));
  return TargetEnvironmentPtr(target_environment);
}

struct Selection {
  bool supported = false;
  TargetProfilePtr profile;
  ResultPtr result;
  const iree_hal_executable_target_t* executable_target = nullptr;
};

static Selection Select(loomc_target_environment_t* environment,
                        const iree_hal_device_spec_t* device_spec,
                        loomc_target_profile_t* requested_profile) {
  FakeHalDevice device = {};
  device.device_spec = device_spec;
  iree_hal_resource_initialize(&kFakeHalDeviceVtable, &device.resource);
  const loomc_iree_hal_target_provider_t* provider =
      loomc_metal_metallib_iree_hal_target_provider();
  const loomc_iree_hal_target_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_IREE_HAL_TARGET_OPTIONS,
      .structure_size = sizeof(loomc_iree_hal_target_options_t),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("fake-metal"),
      .device = reinterpret_cast<iree_hal_device_t*>(&device),
      .queue = nullptr,
      .physical_device_affinity = 0,
      .target_profile = requested_profile,
      .providers = nullptr,
      .provider_count = 0,
  };
  Selection selection;
  loomc_iree_hal_target_selection_t raw = {};
  loomc_result_t* result = nullptr;
  LOOMC_EXPECT_OK(provider->select_target(provider->user_data, environment,
                                          &options, loomc_allocator_system(),
                                          &selection.supported, &raw, &result));
  selection.profile.reset(raw.target_profile);
  selection.result.reset(result);
  selection.executable_target = raw.executable_target;
  return selection;
}

static std::string BundleName(loomc_target_profile_t* profile) {
  const loom_target_profile_t* native =
      loomc_target_profile_get_interop_view(profile);
  if (native == NULL || native->target_bundle == NULL) {
    return std::string();
  }
  return std::string(native->target_bundle->name.data,
                     native->target_bundle->name.size);
}

static std::string TargetKey(const iree_hal_executable_target_t* target) {
  return target ? std::string(target->target_key.data, target->target_key.size)
                : std::string();
}

static TargetProfilePtr SelectProfile(loomc_target_environment_t* environment,
                                      const char* name) {
  loomc_target_profile_t* profile = nullptr;
  LOOMC_EXPECT_OK(
      loomc_target_profile_select(environment, loomc_make_cstring_view(name),
                                  loomc_allocator_system(), &profile));
  return TargetProfilePtr(profile);
}

TEST(LoomcMetalIreeHalTargetTest, Apple10DeviceSelectsApple10Profile) {
  TargetEnvironmentPtr environment = CreateMetalTargetEnvironment();
  DeviceSpecPtr spec = CreateMetalDeviceSpec(IREE_SV("air2.8+bda+apple10"));
  Selection selection = Select(environment.get(), spec.get(), nullptr);
  ASSERT_TRUE(selection.supported);
  ASSERT_NE(selection.result.get(), nullptr);
  EXPECT_TRUE(loomc_result_succeeded(selection.result.get()));
  EXPECT_EQ(BundleName(selection.profile.get()), "metal-apple10");
  EXPECT_EQ(TargetKey(selection.executable_target), "air2.8+bda+apple10");
}

TEST(LoomcMetalIreeHalTargetTest, Apple9DeviceSelectsApple9Profile) {
  TargetEnvironmentPtr environment = CreateMetalTargetEnvironment();
  DeviceSpecPtr spec = CreateMetalDeviceSpec(IREE_SV("air2.8+bda+apple9"));
  Selection selection = Select(environment.get(), spec.get(), nullptr);
  ASSERT_TRUE(selection.supported);
  EXPECT_TRUE(loomc_result_succeeded(selection.result.get()));
  EXPECT_EQ(BundleName(selection.profile.get()), "metal-apple9");
  EXPECT_EQ(TargetKey(selection.executable_target), "air2.8+bda+apple9");
}

TEST(LoomcMetalIreeHalTargetTest, GenericDeviceSelectsApple9Profile) {
  TargetEnvironmentPtr environment = CreateMetalTargetEnvironment();
  DeviceSpecPtr spec = CreateMetalDeviceSpec(iree_string_view_empty());
  Selection selection = Select(environment.get(), spec.get(), nullptr);
  ASSERT_TRUE(selection.supported);
  EXPECT_TRUE(loomc_result_succeeded(selection.result.get()));
  EXPECT_EQ(BundleName(selection.profile.get()), "metal-apple9");
  EXPECT_EQ(TargetKey(selection.executable_target), "air2.8+bda");
}

TEST(LoomcMetalIreeHalTargetTest, OlderProfileRunsOnNewerDeviceGenerically) {
  TargetEnvironmentPtr environment = CreateMetalTargetEnvironment();
  DeviceSpecPtr spec = CreateMetalDeviceSpec(IREE_SV("air2.8+bda+apple10"));
  TargetProfilePtr apple9 = SelectProfile(environment.get(), "metal:apple9");
  Selection selection = Select(environment.get(), spec.get(), apple9.get());
  ASSERT_TRUE(selection.supported);
  EXPECT_TRUE(loomc_result_succeeded(selection.result.get()));
  EXPECT_EQ(BundleName(selection.profile.get()), "metal-apple9");
  EXPECT_EQ(TargetKey(selection.executable_target), "air2.8+bda");
}

TEST(LoomcMetalIreeHalTargetTest, NewerProfileIsRejectedOnOlderDevice) {
  TargetEnvironmentPtr environment = CreateMetalTargetEnvironment();
  TargetProfilePtr apple10 = SelectProfile(environment.get(), "metal:apple10");
  for (iree_string_view_t key :
       {IREE_SV("air2.8+bda+apple9"), iree_string_view_empty()}) {
    DeviceSpecPtr spec = CreateMetalDeviceSpec(key);
    Selection selection = Select(environment.get(), spec.get(), apple10.get());
    ASSERT_TRUE(selection.supported);
    ASSERT_NE(selection.result.get(), nullptr);
    EXPECT_FALSE(loomc_result_succeeded(selection.result.get()));
    EXPECT_EQ(selection.profile.get(), nullptr);
  }
}

}  // namespace
