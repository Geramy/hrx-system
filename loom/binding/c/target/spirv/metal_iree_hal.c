// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loomc/target/spirv/metal_iree_hal.h"

#include "diagnostic.h"
#include "loom/target/arch/spirv/profile.h"
#include "loomc/iree.h"
#include "result.h"
#include "target.h"

// Executable target advertised by the IREE HAL Metal driver.
#define LOOMC_METAL_IREE_HAL_FAMILY "metal"
#define LOOMC_METAL_IREE_HAL_TARGET_KEY "msl3.2+bda"

// Named Loom profile emitting Metal source for that executable target.
#define LOOMC_METAL_IREE_HAL_PROFILE "spirv:msl3.2+bda"

static loomc_status_t loomc_metal_iree_hal_fail_cstring(loomc_result_t* result,
                                                        const char* message) {
  return loomc_result_fail_status_diagnostic_consume(
      result, NULL, LOOMC_DIAGNOSTIC_SEVERITY_ERROR,
      loomc_make_cstring_view("METAL/IREE_HAL"),
      loomc_make_status(LOOMC_STATUS_UNAVAILABLE, message));
}

// Returns the device's Metal executable target, or NULL for other devices.
static const iree_hal_executable_target_t* loomc_metal_iree_hal_query_target(
    const loomc_iree_hal_target_options_t* options) {
  const iree_hal_device_spec_t* device_spec =
      iree_hal_device_spec(options->device);
  if (device_spec == NULL) {
    return NULL;
  }
  const iree_hal_executable_target_selection_t target_selection = {
      .family = IREE_SV(LOOMC_METAL_IREE_HAL_FAMILY),
      .target_key = IREE_SV(LOOMC_METAL_IREE_HAL_TARGET_KEY),
      .kind_flags = IREE_HAL_EXECUTABLE_TARGET_KIND_FLAG_GENERIC,
      .physical_device_affinity = options->physical_device_affinity,
  };
  const iree_hal_executable_target_selection_result_t target_result =
      iree_hal_device_spec_select_executable_target(device_spec,
                                                    &target_selection);
  if (target_result.outcome !=
      IREE_HAL_EXECUTABLE_TARGET_SELECTION_OUTCOME_SELECTED) {
    return NULL;
  }
  return target_result.target;
}

static bool loomc_metal_iree_hal_profile_emits_metal(
    loomc_target_profile_t* target_profile) {
  const loom_spirv_target_profile_t* profile = loom_spirv_target_profile_cast(
      loomc_target_profile_loom_target_profile(target_profile));
  return profile != NULL && profile->base.target_bundle != NULL &&
         profile->base.target_bundle->snapshot->artifact_format ==
             LOOM_TARGET_ARTIFACT_FORMAT_METAL_SOURCE;
}

static loomc_status_t loomc_metal_iree_hal_provider_select_target(
    void* user_data, loomc_target_environment_t* target_environment,
    const loomc_iree_hal_target_options_t* options, loomc_allocator_t allocator,
    bool* out_supported, loomc_iree_hal_target_selection_t* out_selection,
    loomc_result_t** out_result) {
  (void)user_data;
  *out_supported = false;
  *out_selection = (loomc_iree_hal_target_selection_t){0};
  *out_result = NULL;
  const iree_hal_executable_target_t* executable_target =
      loomc_metal_iree_hal_query_target(options);
  if (executable_target == NULL) {
    return loomc_ok_status();
  }
  *out_supported = true;

  loomc_result_t* result = NULL;
  LOOMC_RETURN_IF_ERROR(loomc_result_create(
      LOOMC_STATUS_OK, LOOMC_SOURCE_RETENTION_EXACT, allocator, &result));
  loomc_target_profile_t* target_profile = NULL;
  loomc_status_t status = loomc_ok_status();
  if (options->target_profile != NULL) {
    status = loomc_target_profile_validate_environment(options->target_profile,
                                                       target_environment);
    if (loomc_status_is_ok(status)) {
      if (loomc_metal_iree_hal_profile_emits_metal(options->target_profile)) {
        loomc_target_profile_retain(options->target_profile);
        target_profile = options->target_profile;
      } else {
        status = loomc_metal_iree_hal_fail_cstring(
            result,
            "IREE HAL Metal devices require a Metal source profile such "
            "as " LOOMC_METAL_IREE_HAL_PROFILE);
      }
    }
  } else {
    status = loomc_target_profile_select(
        target_environment,
        loomc_make_cstring_view(LOOMC_METAL_IREE_HAL_PROFILE), allocator,
        &target_profile);
  }
  if (loomc_status_is_ok(status)) {
    if (loomc_result_succeeded(result)) {
      *out_selection = (loomc_iree_hal_target_selection_t){
          .target_profile = target_profile,
          .executable_target = executable_target,
      };
      target_profile = NULL;
    }
    *out_result = result;
    result = NULL;
  }
  loomc_target_profile_release(target_profile);
  loomc_result_release(result);
  return status;
}

const loomc_iree_hal_target_provider_t* loomc_metal_iree_hal_target_provider(
    void) {
  static const loomc_iree_hal_target_provider_t provider = {
      /*.name=*/{"spirv.iree_hal.metal", 20},
      /*.user_data=*/NULL,
      /*.select_target=*/loomc_metal_iree_hal_provider_select_target,
  };
  return &provider;
}
