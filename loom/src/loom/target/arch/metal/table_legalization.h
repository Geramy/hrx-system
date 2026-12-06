// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_METAL_TABLE_LEGALIZATION_H_
#define LOOM_TARGET_ARCH_METAL_TABLE_LEGALIZATION_H_

#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Largest register table, in 32-bit words, selected by a lane-parallel select
// tree. A 16-entry i8 codebook is four words; a 16-entry f16 table is eight.
#define LOOM_METAL_TABLE_LOOKUP_MAX_WORDS 16

// Lowers vector.table.lookup on Apple GPUs, which have no lane-indexed
// register read: a dynamic AIR extractelement goes through thread memory.
// The table is packed into 32-bit words broadcast to every index lane. The
// high index bits pick the word through a select tree and the low bits shift
// the entry down, so each lane costs log2(words) selects and one shift.
// Out-of-range indices read the entry their low bits name; the source
// operation leaves them unspecified.
//
// Applies to rank-one tables of 8-, 16- or 32-bit elements whose entry count
// is a power of two filling between one and
// LOOM_METAL_TABLE_LOOKUP_MAX_WORDS words, indexed by i8, i16 or i32 lanes of
// static shape. Returns false through |out_rewritten| otherwise.
iree_status_t loom_metal_table_lookup_rewrite(
    loom_target_legalization_context_t* context, loom_op_t* op,
    bool* out_rewritten);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_TABLE_LEGALIZATION_H_
