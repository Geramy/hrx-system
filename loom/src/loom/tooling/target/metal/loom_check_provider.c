// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tooling/target/metal/loom_check_provider.h"

#include "loom/tooling/target/metal/loom_check.h"

static const loom_check_emit_provider_t* const kLoomMetalCheckEmitProviders[] =
    {
        &loom_metal_loom_check_emit_provider,
};

const loom_check_provider_t loom_metal_emit_check_provider = {
    .name = IREE_SVL("metal-emit"),
    .emit_providers = kLoomMetalCheckEmitProviders,
    .emit_provider_count = IREE_ARRAYSIZE(kLoomMetalCheckEmitProviders),
};
