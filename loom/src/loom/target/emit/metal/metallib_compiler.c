// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/metal/metallib_compiler.h"

#include "loom/target/arch/metal/ops/ops.h"
#include "loom/target/arch/metal/provider.h"
#include "loom/target/artifact_diagnostics.h"

static iree_status_t loom_metal_metallib_emit(
    const loom_target_emit_request_t* request, bool* out_emitted,
    loom_target_emit_artifact_t* out_artifact) {
  *out_emitted = false;
  *out_artifact = (loom_target_emit_artifact_t){0};
  return loom_target_artifact_emit_requirement(
      request->diagnostic_emitter, NULL, IREE_SV("Metal"),
      IREE_SV("an AIR module writer"));
}

const loom_target_emitter_t loom_metal_metallib_emitter = {
    .name = IREE_SVL("metallib"),
    .public_artifact_format = IREE_SVL("metallib"),
    .default_identifier = IREE_SVL("module.metallib"),
    .target_artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_METALLIB,
    .default_pipeline_options =
        {
            .control_flow_lowering = LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG,
        },
    .emit = loom_metal_metallib_emit,
};

const loom_target_provider_t loom_metal_metallib_provider = {
    .emitter_list =
        {
            .values =
                (const loom_target_emitter_t* const[]){
                    &loom_metal_metallib_emitter},
            .count = 1,
        },
    .canonical_kernel_emitter = &loom_metal_metallib_emitter,
    .canonical_kernel_fact_type = &loom_metal_target_fact_type,
};

static const loom_target_provider_t* const kMetalCompilerProviders[] = {
    &loom_metal_target_provider,
    &loom_metal_metallib_provider,
};

const loom_target_provider_set_t loom_metal_compiler_provider_set = {
    .providers = kMetalCompilerProviders,
    .provider_count = IREE_ARRAYSIZE(kMetalCompilerProviders),
};
