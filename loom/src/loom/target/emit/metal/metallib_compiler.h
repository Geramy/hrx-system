// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_EMIT_METAL_METALLIB_COMPILER_H_
#define LOOM_TARGET_EMIT_METAL_METALLIB_COMPILER_H_

#include "loom/target/provider.h"

#ifdef __cplusplus
extern "C" {
#endif

// Emits Metal Low kernels as AIR bitcode packed into a metallib container.
extern const loom_target_emitter_t loom_metal_metallib_emitter;

// Provider exposing the metallib emitter as the canonical Metal module emitter.
extern const loom_target_provider_t loom_metal_metallib_provider;

// Metal target provider plus the metallib emitter.
extern const loom_target_provider_set_t loom_metal_compiler_provider_set;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_EMIT_METAL_METALLIB_COMPILER_H_
