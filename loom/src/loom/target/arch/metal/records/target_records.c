// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/records/target_records.h"

#include <stdint.h>

// Apple GPU family 9 compute limits: 1024 threads per threadgroup and 32-wide
// SIMD-groups formed from the flattened thread index in the threadgroup.
// Workgroup storage up to 64 KiB is accepted: the first 32 KiB fit threadgroup
// memory (LOOM_METAL_THREADGROUP_MEMORY_BYTE_LIMIT) and larger kernels move
// their whole workgroup storage to dispatch-owned device memory. The
// threadgroup count limits are the ones the Metal HAL device reports in its
// dispatch spec (UINT32_MAX along x, 65535 along y and z).
static const loom_target_snapshot_t kMetalApple9Snapshot = {
    .name = IREE_SVL("metal-apple9"),
    .codegen_format = LOOM_TARGET_CODEGEN_FORMAT_AIR,
    .artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_METALLIB,
    .subgroup_partition = LOOM_TARGET_SUBGROUP_PARTITION_LINEAR,
    .default_pointer_bitwidth = 64,
    .index_bitwidth = 32,
    .maximum_index_bitwidth = 64,
    .offset_bitwidth = 64,
    .max_workgroup_size = {.x = 1024, .y = 1024, .z = 1024},
    .max_flat_workgroup_size = 1024,
    .max_workgroup_storage_bytes = 65536,
    .subgroup_size = 32,
    .max_workgroup_count = {.x = UINT32_MAX, .y = UINT16_MAX, .z = UINT16_MAX},
    .memory_spaces =
        {
            .generic = LOOM_METAL_ADDRESS_SPACE_DEVICE,
            .global = LOOM_METAL_ADDRESS_SPACE_DEVICE,
            .workgroup = LOOM_METAL_ADDRESS_SPACE_THREADGROUP,
            .constant = LOOM_METAL_ADDRESS_SPACE_CONSTANT,
            .private_memory = LOOM_METAL_ADDRESS_SPACE_THREAD,
            .host = UINT32_MAX,
            .descriptor = UINT32_MAX,
        },
};

// Apple GPU family 10 (M5 class) has the family 9 compute limits; it differs
// in its matrix features (loom_metal_target_matrix_features).
static const loom_target_snapshot_t kMetalApple10Snapshot = {
    .name = IREE_SVL("metal-apple10"),
    .codegen_format = LOOM_TARGET_CODEGEN_FORMAT_AIR,
    .artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_METALLIB,
    .subgroup_partition = LOOM_TARGET_SUBGROUP_PARTITION_LINEAR,
    .default_pointer_bitwidth = 64,
    .index_bitwidth = 32,
    .maximum_index_bitwidth = 64,
    .offset_bitwidth = 64,
    .max_workgroup_size = {.x = 1024, .y = 1024, .z = 1024},
    .max_flat_workgroup_size = 1024,
    .max_workgroup_storage_bytes = 65536,
    .subgroup_size = 32,
    .max_workgroup_count = {.x = UINT32_MAX, .y = UINT16_MAX, .z = UINT16_MAX},
    .memory_spaces =
        {
            .generic = LOOM_METAL_ADDRESS_SPACE_DEVICE,
            .global = LOOM_METAL_ADDRESS_SPACE_DEVICE,
            .workgroup = LOOM_METAL_ADDRESS_SPACE_THREADGROUP,
            .constant = LOOM_METAL_ADDRESS_SPACE_CONSTANT,
            .private_memory = LOOM_METAL_ADDRESS_SPACE_THREAD,
            .host = UINT32_MAX,
            .descriptor = UINT32_MAX,
        },
};

static const loom_target_export_plan_t kMetalHalKernelExportPlan = {
    .name = IREE_SVL("metal-hal-kernel"),
    .abi_kind = LOOM_TARGET_ABI_HAL_KERNEL,
    .linkage = LOOM_TARGET_LINKAGE_DEFAULT,
};

static const loom_target_config_t kMetalAirCoreConfig = {
    .name = IREE_SVL("metal.air.core"),
    .schedule_model_stable_id = LOOM_METAL_AIR_CORE_STABLE_ID,
    .contract_set =
        {
            .stable_id = LOOM_METAL_AIR_CORE_STABLE_ID,
            .spelling = IREE_SVL("metal.air.core"),
        },
};

// Family 10 adds the neural accelerators: the tensor-operation descriptor and
// the wide metal.value lane rows gated on it.
static const loom_target_config_t kMetalAirCoreTensorOpsConfig = {
    .name = IREE_SVL("metal.air.core"),
    .schedule_model_stable_id = LOOM_METAL_AIR_CORE_STABLE_ID,
    .contract_set =
        {
            .stable_id = LOOM_METAL_AIR_CORE_STABLE_ID,
            .spelling = IREE_SVL("metal.air.core"),
        },
    .contract_feature_bits = LOOM_METAL_CONTRACT_FEATURE_TENSOR_OPS,
};

const loom_target_bundle_t loom_metal_low_target_bundle_apple9 = {
    .name = IREE_SVL("metal-apple9"),
    .snapshot = &kMetalApple9Snapshot,
    .export_plan = &kMetalHalKernelExportPlan,
    .config = &kMetalAirCoreConfig,
};

const loom_target_bundle_t loom_metal_low_target_bundle_apple10 = {
    .name = IREE_SVL("metal-apple10"),
    .snapshot = &kMetalApple10Snapshot,
    .export_plan = &kMetalHalKernelExportPlan,
    .config = &kMetalAirCoreTensorOpsConfig,
};

static const loom_target_bundle_t* const kMetalTargetBundleValues[] = {
    NULL,
    &loom_metal_low_target_bundle_apple9,
    &loom_metal_low_target_bundle_apple10,
};

const loom_target_bundle_table_t loom_metal_target_bundles = {
    .values = kMetalTargetBundleValues,
    .count = IREE_ARRAYSIZE(kMetalTargetBundleValues),
};

// Indexed by loom_metal_target_kind_t. Every Metal 4 device runs tensor
// operations, but only family 10 runs them on neural accelerators; elsewhere
// they would be Apple's shader-core emulation, so only apple10 claims them.
static const loom_metal_matrix_feature_bits_t kMetalMatrixFeatures[] = {
    0,
    LOOM_METAL_MATRIX_FEATURE_SIMDGROUP_MATRIX,
    LOOM_METAL_MATRIX_FEATURE_SIMDGROUP_MATRIX |
        LOOM_METAL_MATRIX_FEATURE_TENSOR_OPS,
};

loom_metal_matrix_feature_bits_t loom_metal_target_matrix_features(
    uint32_t target_kind) {
  return target_kind < IREE_ARRAYSIZE(kMetalMatrixFeatures)
             ? kMetalMatrixFeatures[target_kind]
             : 0;
}

// Indexed by loom_metal_target_kind_t, as bits of loom_metal_target_kind_t:
// the target rows whose records each row satisfies. Apple GPU families are
// cumulative (MTLGPUFamily): a family 10 device supports everything a family 9
// device does, so a family 9 record runs on it, but not the reverse.
static const uint32_t kMetalSatisfiedTargetKinds[] = {
    0,
    1u << 1,
    (1u << 1) | (1u << 2),
};
static_assert(IREE_ARRAYSIZE(kMetalSatisfiedTargetKinds) ==
                  IREE_ARRAYSIZE(kMetalTargetBundleValues),
              "every Metal target row states the rows it satisfies");

bool loom_metal_target_kind_satisfies(uint32_t effective_kind,
                                      uint32_t required_kind) {
  return effective_kind < IREE_ARRAYSIZE(kMetalSatisfiedTargetKinds) &&
         required_kind < IREE_ARRAYSIZE(kMetalSatisfiedTargetKinds) &&
         iree_all_bits_set(kMetalSatisfiedTargetKinds[effective_kind],
                           1u << required_kind);
}
