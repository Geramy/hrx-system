// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loomc/target/metal/iree_hal.h"

#include "diagnostic.h"
#include "loom/target/profile.h"
#include "loom/target/types.h"
#include "loomc/iree.h"
#include "result.h"
#include "target.h"

#define LOOMC_METAL_METALLIB_IREE_HAL_FAMILY "metal"
#define LOOMC_METAL_METALLIB_IREE_HAL_TARGET_KEY "air2.8+bda"

#define LOOMC_METAL_METALLIB_IREE_HAL_PROFILE "metal:apple9"

// One Apple GPU family the device may advertise as an exact executable target.
// Exact keys match the Metal driver's executable.h.
typedef struct loomc_metal_metallib_iree_hal_family_t {
  // Exact HAL target key.
  const char* target_key;
  // Named Loom profile compiled for the family.
  const char* profile;
  // Target bundle name of |profile|.
  const char* bundle_name;
} loomc_metal_metallib_iree_hal_family_t;

// Newest family first; code for a family runs on every newer one.
static const loomc_metal_metallib_iree_hal_family_t
    kLoomcMetalMetallibIreeHalFamilies[] = {
        {"air2.8+bda+apple10", "metal:apple10", "metal-apple10"},
        {"air2.8+bda+apple9", "metal:apple9", "metal-apple9"},
};

static loomc_status_t loomc_metal_metallib_iree_hal_fail_cstring(
    loomc_result_t* result, const char* message) {
  return loomc_result_fail_status_diagnostic_consume(
      result, NULL, LOOMC_DIAGNOSTIC_SEVERITY_ERROR,
      loomc_make_cstring_view("METAL/IREE_HAL"),
      loomc_make_status(LOOMC_STATUS_UNAVAILABLE, message));
}

static const iree_hal_executable_target_t*
loomc_metal_metallib_iree_hal_query_target(
    const loomc_iree_hal_target_options_t* options, const char* target_key,
    iree_hal_executable_target_kind_flags_t kind_flags) {
  const iree_hal_device_spec_t* device_spec =
      iree_hal_device_spec(options->device);
  if (device_spec == NULL) {
    return NULL;
  }
  const iree_hal_executable_target_selection_t target_selection = {
      .family = IREE_SV(LOOMC_METAL_METALLIB_IREE_HAL_FAMILY),
      .target_key = iree_make_cstring_view(target_key),
      .kind_flags = kind_flags,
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

// Returns the newest family the device advertises as an exact target and that
// target, or NULL when it advertises none.
static const loomc_metal_metallib_iree_hal_family_t*
loomc_metal_metallib_iree_hal_query_family(
    const loomc_iree_hal_target_options_t* options,
    const iree_hal_executable_target_t** out_target) {
  *out_target = NULL;
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(kLoomcMetalMetallibIreeHalFamilies); ++i) {
    const loomc_metal_metallib_iree_hal_family_t* family =
        &kLoomcMetalMetallibIreeHalFamilies[i];
    *out_target = loomc_metal_metallib_iree_hal_query_target(
        options, family->target_key,
        IREE_HAL_EXECUTABLE_TARGET_KIND_FLAG_EXACT);
    if (*out_target != NULL) {
      return family;
    }
  }
  return NULL;
}

// Returns the family a caller profile compiles for, or NULL for a profile
// that names no modeled family.
static const loomc_metal_metallib_iree_hal_family_t*
loomc_metal_metallib_iree_hal_profile_family(
    loomc_target_profile_t* target_profile) {
  const loom_target_profile_t* profile =
      loomc_target_profile_loom_target_profile(target_profile);
  if (profile == NULL || profile->target_bundle == NULL) {
    return NULL;
  }
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(kLoomcMetalMetallibIreeHalFamilies); ++i) {
    if (iree_string_view_equal(
            profile->target_bundle->name,
            iree_make_cstring_view(
                kLoomcMetalMetallibIreeHalFamilies[i].bundle_name))) {
      return &kLoomcMetalMetallibIreeHalFamilies[i];
    }
  }
  return NULL;
}

// Returns whether code compiled for |profile_family| runs on a device whose
// newest advertised family is |device_family|. Without an exact target only
// the oldest modeled family is assumed. A profile naming no modeled family is
// the caller's responsibility.
static bool loomc_metal_metallib_iree_hal_family_runs_on(
    const loomc_metal_metallib_iree_hal_family_t* profile_family,
    const loomc_metal_metallib_iree_hal_family_t* device_family) {
  if (profile_family == NULL) {
    return true;
  }
  const loomc_metal_metallib_iree_hal_family_t* oldest =
      &kLoomcMetalMetallibIreeHalFamilies
          [IREE_ARRAYSIZE(kLoomcMetalMetallibIreeHalFamilies) - 1];
  return device_family != NULL ? profile_family >= device_family
                               : profile_family == oldest;
}

static bool loomc_metal_metallib_iree_hal_profile_emits_metallib(
    loomc_target_profile_t* target_profile) {
  const loom_target_profile_t* profile =
      loomc_target_profile_loom_target_profile(target_profile);
  return profile != NULL && profile->target_bundle != NULL &&
         profile->target_bundle->snapshot != NULL &&
         profile->target_bundle->snapshot->artifact_format ==
             LOOM_TARGET_ARTIFACT_FORMAT_METALLIB;
}

static loomc_status_t loomc_metal_metallib_iree_hal_provider_select_target(
    void* user_data, loomc_target_environment_t* target_environment,
    const loomc_iree_hal_target_options_t* options, loomc_allocator_t allocator,
    bool* out_supported, loomc_iree_hal_target_selection_t* out_selection,
    loomc_result_t** out_result) {
  (void)user_data;
  *out_supported = false;
  *out_selection = (loomc_iree_hal_target_selection_t){0};
  *out_result = NULL;
  const iree_hal_executable_target_t* generic_target =
      loomc_metal_metallib_iree_hal_query_target(
          options, LOOMC_METAL_METALLIB_IREE_HAL_TARGET_KEY,
          IREE_HAL_EXECUTABLE_TARGET_KIND_FLAG_GENERIC);
  if (generic_target == NULL) {
    return loomc_ok_status();
  }
  *out_supported = true;
  const iree_hal_executable_target_t* exact_target = NULL;
  const loomc_metal_metallib_iree_hal_family_t* device_family =
      loomc_metal_metallib_iree_hal_query_family(options, &exact_target);
  const iree_hal_executable_target_t* executable_target = generic_target;

  loomc_result_t* result = NULL;
  LOOMC_RETURN_IF_ERROR(loomc_result_create(
      LOOMC_STATUS_OK, LOOMC_SOURCE_RETENTION_EXACT, allocator, &result));
  loomc_target_profile_t* target_profile = NULL;
  loomc_status_t status = loomc_ok_status();
  if (options->target_profile != NULL) {
    status = loomc_target_profile_validate_environment(options->target_profile,
                                                       target_environment);
    if (loomc_status_is_ok(status)) {
      const loomc_metal_metallib_iree_hal_family_t* profile_family =
          loomc_metal_metallib_iree_hal_profile_family(options->target_profile);
      if (!loomc_metal_metallib_iree_hal_profile_emits_metallib(
              options->target_profile)) {
        status = loomc_metal_metallib_iree_hal_fail_cstring(
            result,
            "IREE HAL Metal metallib devices require a metallib profile such "
            "as " LOOMC_METAL_METALLIB_IREE_HAL_PROFILE);
      } else if (!loomc_metal_metallib_iree_hal_family_runs_on(profile_family,
                                                               device_family)) {
        status = loomc_metal_metallib_iree_hal_fail_cstring(
            result,
            "the Metal device does not advertise the Apple GPU family the "
            "selected profile compiles for");
      } else {
        loomc_target_profile_retain(options->target_profile);
        target_profile = options->target_profile;
        if (profile_family != NULL && profile_family == device_family) {
          executable_target = exact_target;
        }
      }
    }
  } else if (device_family != NULL) {
    status = loomc_target_profile_select(
        target_environment, loomc_make_cstring_view(device_family->profile),
        allocator, &target_profile);
    executable_target = exact_target;
  } else {
    status = loomc_target_profile_select(
        target_environment,
        loomc_make_cstring_view(LOOMC_METAL_METALLIB_IREE_HAL_PROFILE),
        allocator, &target_profile);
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

const loomc_iree_hal_target_provider_t*
loomc_metal_metallib_iree_hal_target_provider(void) {
  static const loomc_iree_hal_target_provider_t provider = {
      /*.name=*/{"metal.iree_hal.metallib", 23},
      /*.user_data=*/NULL,
      /*.select_target=*/loomc_metal_metallib_iree_hal_provider_select_target,
  };
  return &provider;
}
