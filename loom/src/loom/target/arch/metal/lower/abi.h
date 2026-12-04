// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_METAL_LOWER_ABI_H_
#define LOOM_TARGET_ARCH_METAL_LOWER_ABI_H_

#include "iree/base/api.h"
#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Maps one source function argument onto the Metal HAL kernel ABI.
//
// HAL kernel buffer arguments become HAL-binding resources carried as
// metal.ptr.device registers; their address is read from the binding table
// named by the dispatch root in buffer(0). Every other argument is a direct
// value loaded from the inline-constant block that follows the root.
iree_status_t loom_metal_map_argument(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_function_op, uint16_t source_argument_index,
    loom_value_id_t source_argument_id,
    loom_low_lower_abi_argument_t* out_argument);

// Records the HAL-visible logical signature of a Metal HAL kernel as its
// `signature` ABI layout field. Bindings appear as buffers in source order;
// the AIR writer derives the HAL parameter reflection from it.
iree_status_t loom_metal_map_abi_layout(
    void* user_data, loom_low_lower_context_t* context,
    loom_low_lower_abi_layout_kind_t layout_kind, const loom_type_t* arg_types,
    iree_host_size_t arg_count, const loom_type_t* result_types,
    iree_host_size_t result_count, iree_arena_allocator_t* scratch_arena,
    loom_named_attr_slice_t* out_abi_layout);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // LOOM_TARGET_ARCH_METAL_LOWER_ABI_H_
