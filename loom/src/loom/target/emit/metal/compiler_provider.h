// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_EMIT_METAL_COMPILER_PROVIDER_H_
#define LOOM_TARGET_EMIT_METAL_COMPILER_PROVIDER_H_

#include "loom/target/provider.h"

#ifdef __cplusplus
extern "C" {
#endif

// Contributes the MSL source emitter for logical SPIR-V Low programs whose
// target profile selects the Metal source artifact format.
extern const loom_target_provider_t loom_metal_source_compiler_provider;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_EMIT_METAL_COMPILER_PROVIDER_H_
