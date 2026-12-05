// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Immutable Metal target facts.

#ifndef LOOM_TARGET_ARCH_METAL_FACTS_H_
#define LOOM_TARGET_ARCH_METAL_FACTS_H_

#include "loom/target/facts.h"

#ifdef __cplusplus
extern "C" {
#endif

// Fact type of metal.target records. Metal facts are the common
// loom_target_facts_t; the selector is the loom_metal_target_kind_t row. A
// record is satisfied by its own row and by every later Apple GPU family
// (loom_metal_target_kind_satisfies); the effective row keeps its own facts.
extern const loom_target_fact_type_t loom_metal_target_fact_type;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_FACTS_H_
