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
// their whole workgroup storage to dispatch-owned device memory.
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

const loom_target_bundle_t loom_metal_low_target_bundle_apple9 = {
    .name = IREE_SVL("metal-apple9"),
    .snapshot = &kMetalApple9Snapshot,
    .export_plan = &kMetalHalKernelExportPlan,
    .config = &kMetalAirCoreConfig,
};

static const loom_target_bundle_t* const kMetalTargetBundleValues[] = {
    NULL,
    &loom_metal_low_target_bundle_apple9,
};

const loom_target_bundle_table_t loom_metal_target_bundles = {
    .values = kMetalTargetBundleValues,
    .count = IREE_ARRAYSIZE(kMetalTargetBundleValues),
};
