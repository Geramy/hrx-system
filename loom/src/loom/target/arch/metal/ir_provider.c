// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/ir_provider.h"

#include "loom/target/arch/metal/descriptors/low_registry.h"
#include "loom/target/arch/metal/facts.h"
#include "loom/target/arch/metal/ops/ops.h"
#include "loom/target/arch/metal/ops/registry.h"

const loom_target_provider_t loom_metal_ir_target_provider = {
    .register_context = loom_metal_ops_register_dialect,
    .initialize_low_descriptor_registry =
        loom_metal_low_descriptor_registry_initialize,
    .target_fact_type = &loom_metal_target_fact_type,
};
