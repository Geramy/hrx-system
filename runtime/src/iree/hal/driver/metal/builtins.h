// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_METAL_BUILTINS_H_
#define IREE_HAL_DRIVER_METAL_BUILTINS_H_

#import <Metal/Metal.h>

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Element widths used by the builtin transfer kernels, selected per command by
// the alignment of every address, row length, and used stride.
typedef enum iree_hal_metal_builtin_width_e {
  IREE_HAL_METAL_BUILTIN_WIDTH_1 = 0,
  IREE_HAL_METAL_BUILTIN_WIDTH_4 = 1,
  IREE_HAL_METAL_BUILTIN_WIDTH_16 = 2,
  IREE_HAL_METAL_BUILTIN_WIDTH_COUNT = 3,
} iree_hal_metal_builtin_width_t;

// Compute pipelines implementing fill and copy over GPU virtual addresses.
// Every operand is addressed through MTLBuffer.gpuAddress so the kernels share
// the residency model of BDA executables and need no argument bindings.
typedef struct iree_hal_metal_builtins_t {
  id<MTLComputePipelineState> fill[IREE_HAL_METAL_BUILTIN_WIDTH_COUNT];
  id<MTLComputePipelineState> copy[IREE_HAL_METAL_BUILTIN_WIDTH_COUNT];
} iree_hal_metal_builtins_t;

iree_status_t iree_hal_metal_builtins_initialize(
    id<MTLDevice> device, iree_hal_metal_builtins_t* out_builtins);

void iree_hal_metal_builtins_deinitialize(iree_hal_metal_builtins_t* builtins);

// Encodes a copy of the useful bytes of |region| between GPU addresses.
void iree_hal_metal_builtins_encode_copy(
    const iree_hal_metal_builtins_t* builtins,
    id<MTLComputeCommandEncoder> encoder, uint64_t source_address,
    uint64_t target_address, const iree_hal_transfer_region_t* region);

// Encodes a fill of the useful bytes of |region| at |target_address| with a
// 1, 2, or 4 byte |pattern| that restarts at the first byte of every row.
void iree_hal_metal_builtins_encode_fill(
    const iree_hal_metal_builtins_t* builtins,
    id<MTLComputeCommandEncoder> encoder, uint64_t target_address,
    const iree_hal_fill_region_t* region, uint32_t pattern,
    iree_host_size_t pattern_length);

// Replicates a 1, 2, or 4 byte pattern into a 32-bit word.
static inline uint32_t iree_hal_metal_replicate_pattern(
    const void* pattern, iree_host_size_t pattern_length) {
  uint32_t value = 0;
  memcpy(&value, pattern, pattern_length);
  if (pattern_length == 1) {
    value *= UINT32_C(0x01010101);
  }
  if (pattern_length == 2) {
    value |= value << 16;
  }
  return value;
}

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_METAL_BUILTINS_H_
