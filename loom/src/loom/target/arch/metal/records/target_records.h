// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Metal target-family records.

#ifndef LOOM_TARGET_ARCH_METAL_RECORDS_TARGET_RECORDS_H_
#define LOOM_TARGET_ARCH_METAL_RECORDS_TARGET_RECORDS_H_

#include "loom/target/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Stable identity of the metal.air.core descriptor set, contract set and
// schedule model (stable_id_from_string("metal.air.core")).
#define LOOM_METAL_AIR_CORE_STABLE_ID UINT64_C(0x5bd7f35177595063)

// AIR address spaces used by Metal kernels.
// Threadgroup memory available to one kernel on every supported Apple GPU
// family. Workgroup storage up to the profile's max_workgroup_storage_bytes
// beyond this is backed by a per-workgroup slice of dispatch device memory.
#define LOOM_METAL_THREADGROUP_MEMORY_BYTE_LIMIT 32768u

// Widest vector a metal.value register carries; source legality rejects wider
// vectors before lowering. MSL spells at most four lanes, but the Apple backend
// legalizes wider LLVM vectors. Matches _MAXIMUM_VECTOR_LANES in contracts.py.
#define LOOM_METAL_VALUE_MAX_LANES 16

// Widest floating-point vector a metal.value register carries on targets with
// LOOM_METAL_MATRIX_FEATURE_TENSOR_OPS: one lane's share of a 32x32
// tensor-operation operand.
#define LOOM_METAL_WIDE_VALUE_MAX_LANES 32

enum {
  LOOM_METAL_ADDRESS_SPACE_THREAD = 0,
  LOOM_METAL_ADDRESS_SPACE_DEVICE = 1,
  LOOM_METAL_ADDRESS_SPACE_CONSTANT = 2,
  LOOM_METAL_ADDRESS_SPACE_THREADGROUP = 3,
};

// Contract feature bits of a Metal target config. Descriptors that need a
// feature carry it in their feature mask (METAL_CONTRACT_FEATURE_* in
// descriptors.py).
enum loom_metal_contract_feature_bits_e {
  // Tensor-operation matmul2d and the 17-32 lane floating-point metal.value
  // rows its operands need (LOOM_METAL_WIDE_VALUE_MAX_LANES).
  LOOM_METAL_CONTRACT_FEATURE_TENSOR_OPS = 1u << 0,
};

extern const loom_target_bundle_t loom_metal_low_target_bundle_apple9;
extern const loom_target_bundle_t loom_metal_low_target_bundle_apple10;

// Matrix execution units a Metal target row may select.
typedef uint32_t loom_metal_matrix_feature_bits_t;
enum loom_metal_matrix_feature_bits_e {
  // simdgroup_matrix 8x8 multiply-accumulate on the shader cores.
  LOOM_METAL_MATRIX_FEATURE_SIMDGROUP_MATRIX = 1u << 0,
  // Metal 4 tensor-operation matmul2d (MetalPerformancePrimitives) on the GPU
  // neural accelerators. Register operands are emitted as the family 10
  // 16x16x16 multiply-accumulate intrinsics that the macOS 26.2
  // cooperative-tensor helpers (`__tensorops_impl_matmul2d_op_*`) reduce to.
  // The macOS 26.0 helpers give wrong results for register operands, and the
  // 27.0 `_v2` forms (4-bit, fp8, block scales) need macOS 27.
  LOOM_METAL_MATRIX_FEATURE_TENSOR_OPS = 1u << 1,
};

// Returns the matrix features of the Metal target row |target_kind|
// (a loom_metal_target_kind_t).
loom_metal_matrix_feature_bits_t loom_metal_target_matrix_features(
    uint32_t target_kind);

// Returns whether a function version specialized for the Metal target row
// |effective_kind| satisfies a record authored for |required_kind| (both
// loom_metal_target_kind_t). Apple GPU families are cumulative, so a newer
// family satisfies an older family's records.
bool loom_metal_target_kind_satisfies(uint32_t effective_kind,
                                      uint32_t required_kind);

extern const loom_target_bundle_table_t loom_metal_target_bundles;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_RECORDS_TARGET_RECORDS_H_
