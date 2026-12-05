// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Metal source representation provider.
//
// One shared representation plan per function carries both Metal policies:
// index carriers (index.h) and wave32 matrix accumulator realizations
// (matrix_fragment.h). Their representation IDs and boundary actions are
// disjoint, and each policy records only values of its own kind.

#ifndef LOOM_TARGET_ARCH_METAL_LOWER_SOURCE_REPRESENTATION_H_
#define LOOM_TARGET_ARCH_METAL_LOWER_SOURCE_REPRESENTATION_H_

#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

// Source-plan observer solving index carriers and accumulator realizations.
extern const loom_low_lower_source_plan_observer_t
    loom_metal_source_representation_observer;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_LOWER_SOURCE_REPRESENTATION_H_
