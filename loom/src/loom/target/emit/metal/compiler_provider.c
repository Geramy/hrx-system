// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/metal/compiler_provider.h"

#include "loom/target/emit/metal/source_emitter.h"

// The SPIR-V binary compiler provider owns the canonical kernel emitter of the
// logical SPIR-V fact type. Kernel compilation selects this emitter when the
// target profile's bundle requests the Metal source artifact format.
const loom_target_provider_t loom_metal_source_compiler_provider = {
    .emitter_list =
        {
            .values =
                (const loom_target_emitter_t* const[]){
                    &loom_metal_source_emitter},
            .count = 1,
        },
};
