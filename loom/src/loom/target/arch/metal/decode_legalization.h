// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_METAL_DECODE_LEGALIZATION_H_
#define LOOM_TARGET_ARCH_METAL_DECODE_LEGALIZATION_H_

#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Rewrites a vector.decode of packed E2M1 nibbles. Each payload word becomes
// eight f32 lanes built from the E2M1 bits, multiplied by the word's E8M0 or
// E4M3FN scale and rounded once to the result type. Other schemas are left to
// the shared scalar decode.
iree_status_t loom_metal_legalize_vector_decode(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_DECODE_LEGALIZATION_H_
