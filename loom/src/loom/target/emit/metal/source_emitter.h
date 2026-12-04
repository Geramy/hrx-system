// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Metal Shading Language source emission for structured logical SPIR-V Low.
//
// Apple GPUs consume the same prepared Low program as the SPIR-V binary
// emitter: the shared SPIR-V program planner selects roots and orders helpers,
// and every Low packet keeps its SPIR-V descriptor row. This emitter prints the
// rows as MSL expressions and the structured low.scf regions as C control
// flow. HAL kernels use the raw-BDA dispatch ABI of the Vulkan HAL: buffer(0)
// holds the 32-byte dispatch root followed by inline constant words, and
// buffer bindings are raw device addresses read from the binding table.

#ifndef LOOM_TARGET_EMIT_METAL_SOURCE_EMITTER_H_
#define LOOM_TARGET_EMIT_METAL_SOURCE_EMITTER_H_

#include "iree/base/api.h"
#include "loom/target/emit/spirv/module_compiler.h"
#include "loom/target/provider.h"

#ifdef __cplusplus
extern "C" {
#endif

// Plans and emits one MSL source artifact. Structured semantic rejection
// returns OK with |out_emitted| false and no artifact.
iree_status_t loom_metal_compile_source_artifact(
    const loom_target_emit_request_t* request,
    const loom_spirv_compile_options_t* options, bool* out_emitted,
    loom_target_emit_artifact_t* out_artifact);

// MSL source emitter composed by target-owned provider joins.
extern const loom_target_emitter_t loom_metal_source_emitter;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_EMIT_METAL_SOURCE_EMITTER_H_
