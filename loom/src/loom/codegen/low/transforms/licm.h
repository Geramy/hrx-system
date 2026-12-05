// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_CODEGEN_LOW_TRANSFORMS_LICM_H_
#define LOOM_CODEGEN_LOW_TRANSFORMS_LICM_H_

#include "loom/pass/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Static metadata for loop-invariant code motion over Low CFG regions.
const loom_pass_info_t* loom_low_licm_pass_info(void);

// Hoists loop-invariant machine expressions of Low function and kernel
// definitions into loop preheaders. Natural loops are visited inner to outer,
// so an enclosing loop reconsiders work hoisted out of its nested loops. A
// preheader is the unique entry predecessor of the header whose only successor
// is that header; loops without one are left unchanged and no blocks are
// created.
//
// Hoisting runs work on every entry into the loop, including from blocks that
// do not execute on every iteration. A candidate therefore produces results,
// has no regions, and is pure, shareable, and speculatable: descriptor packets
// must declare SAFE_TO_SPECULATE and carry no implicit architectural state
// operand, while structural operations must carry the generic
// SAFE_TO_SPECULATE trait. Memory accesses, convergent or collective work,
// ownership transfers, and partial operations such as integer division stay in
// place. Every operand, result-type capture, and attribute capture must be
// available before the preheader terminator. Moved operations keep their
// relative order; block arguments are unchanged. Functions with a locked
// schedule or fixed allocation keep their authored order.
iree_status_t loom_low_licm_run(loom_pass_t* pass, loom_module_t* module,
                                loom_func_like_t function);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_TRANSFORMS_LICM_H_
