// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TOOLING_TARGET_METAL_LOOM_CHECK_H_
#define LOOM_TOOLING_TARGET_METAL_LOOM_CHECK_H_

#include "loom/tools/loom-check/execute.h"

#ifdef __cplusplus
extern "C" {
#endif

// `emit metallib`: compiles to the native Metal artifact and prints the
// container's text records (version line and per-export dispatch metadata).
extern const loom_check_emit_provider_t loom_metal_loom_check_emit_provider;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TOOLING_TARGET_METAL_LOOM_CHECK_H_
