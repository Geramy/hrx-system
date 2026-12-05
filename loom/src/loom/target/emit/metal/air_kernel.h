// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Translation of one Metal target-low kernel into an AIR kernel function.
//
// Kernel ABI (the IREE HAL Metal raw-address dispatch contract):
//   - buffer(0) is a `constant uchar*` push block. Its first 32 bytes are the
//     dispatch root; the root's first word is the device address of a table of
//     64-bit binding addresses. HAL inline constants follow the root.
//   - Every low.resource<hal_binding> index N reads table[N] and converts it
//     to a device pointer. Direct kernel arguments are loaded from the
//     inline-constant block, one 32-bit word per argument narrower than 64
//     bits and two words otherwise.
//   - Thread-position builtins are declared as kernel parameters with the
//     MSL types Apple's compiler uses (uint3 / uint).
//
// Values carry their LLVM type from the register's semantic value type.
// Pointers are carried as `i8 addrspace(N)*` and reinterpreted at each memory
// access. Low block arguments become phis; low.br and low.cond_br become
// branches. Each kernel's dispatch reflection is appended to the executable's
// metadata comment block in the iree.metal.bda.v1 record grammar.

#ifndef LOOM_TARGET_EMIT_METAL_AIR_KERNEL_H_
#define LOOM_TARGET_EMIT_METAL_AIR_KERNEL_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/ir/ir.h"
#include "loom/target/emit/metal/air_module.h"

#ifdef __cplusplus
extern "C" {
#endif

// Byte length of the dispatch root at the start of buffer(0).
#define LOOM_METAL_AIR_DISPATCH_ROOT_BYTE_LENGTH 32u

// Alignment of the device memory pool holding workgroup storage that exceeds
// threadgroup memory (see the workgroup_storage_pool metadata record).
#define LOOM_METAL_AIR_WORKGROUP_STORAGE_ALIGNMENT 256u

typedef struct loom_metal_air_kernel_options_t {
  // Name of the exported kernel function and of its metadata records.
  iree_string_view_t export_name;
  // Descriptor set the kernel's descriptor packets resolve against.
  const loom_low_descriptor_set_t* descriptor_set;
  // Diagnostic emitter scoped to the kernel's export.
  iree_diagnostic_emitter_t diagnostic_emitter;
} loom_metal_air_kernel_options_t;

// Emits the low.kernel.def |function_op| of |module| into |air_module| as an
// AIR kernel and appends its dispatch metadata records to |metadata|.
//
// Unsupported constructs are reported through the options' diagnostic emitter
// and leave |*out_accepted| false; |air_module| and |metadata| are then in an
// unspecified state and must not be serialized. |arena| holds per-kernel
// scratch storage.
iree_status_t loom_metal_air_emit_kernel(
    loom_module_t* module, const loom_op_t* function_op,
    const loom_metal_air_kernel_options_t* options,
    iree_arena_allocator_t* arena, loom_metal_air_module_t* air_module,
    iree_string_builder_t* metadata, bool* out_accepted);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_EMIT_METAL_AIR_KERNEL_H_
