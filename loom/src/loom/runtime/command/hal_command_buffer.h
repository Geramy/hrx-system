// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_COMMAND_HAL_COMMAND_BUFFER_H_
#define LOOM_RUNTIME_COMMAND_HAL_COMMAND_BUFFER_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "loom/runtime/command/program.h"

#ifdef __cplusplus
extern "C" {
#endif

// Implementation of one program-local kernel requirement, resolved at load
// time.
typedef struct loom_cmd_program_hal_entry_t {
  // Borrowed executable loaded for the command buffer's exact queue family.
  iree_hal_executable_t* executable;
  // Executable-local function implementing the requirement.
  iree_hal_executable_function_t function;
} loom_cmd_program_hal_entry_t;

// Roots of one recorded program repetition.
typedef struct loom_cmd_program_hal_repetition_t {
  // Fixed roots in the program's dense requirement order.
  const iree_hal_buffer_binding_t* fixed_bindings;
  // Binding-table slot added to every rebindable root index.
  uint32_t binding_table_base;
} loom_cmd_program_hal_repetition_t;

// Materializes a parsed portable program into a reusable HAL command buffer.
// This cold path combines logical command arguments with executable reflection;
// it does not inspect source IR or assign meanings to the program's buffer
// slots. |fixed_bindings| and |entries| are in the program's dense requirement
// order. Fixed binding ranges are the roots against which artifact-relative
// command ranges are resolved. Successful recording retains their buffers and
// the executables. Artifact bytes and input arrays may be released when this
// returns. Rebindable slots,
// including the transient slab, must be supplied at issue time; recording
// allocates none of their backing storage. |out_command_buffer| is untouched on
// failure. |mode| selects HAL recording policy, including retained profiling
// metadata when a caller intends to profile these reusable commands.
// |scratch_allocator| supplies only transient reflection and recording storage;
// no allocation from it survives this call. HAL objects use the queue family's
// allocator. An arena may be reset immediately after recording completes.
// A non-NULL range selects complete contiguous barrier waves. NULL selects the
// complete program. Ranges retain the original binding/parameter layout; the
// caller preserves live workspace and orders successive ranges with semaphores.
// Every recording acquires external payload visibility before its first wave
// and releases writes after its last wave. This includes indirect count
// buffers; queue execution provides completion ordering without inferring cache
// actions.
// Timestamp commands return UNIMPLEMENTED until clock capture is supported by
// this materializer; they are never discarded or replaced by host samples.
iree_status_t loom_cmd_program_hal_command_buffer_create(
    const iree_hal_queue_family_t* queue_family,
    iree_hal_command_buffer_mode_t mode, const loom_cmd_program_t* program,
    const loom_cmd_program_command_range_t* range,
    iree_host_size_t fixed_buffer_count,
    const iree_hal_buffer_binding_t* fixed_bindings,
    iree_host_size_t entry_count, const loom_cmd_program_hal_entry_t* entries,
    iree_allocator_t scratch_allocator,
    iree_hal_command_buffer_t** out_command_buffer);

// Records the complete program |repetition_count| times into one reusable HAL
// command buffer, as one queue submission executes them. Each repetition binds
// its own fixed roots and reads its rebindable roots from binding-table slots
// starting at its |binding_table_base|; |binding_capacity| covers every slot.
// Repetitions are ordered like successive barrier waves: each observes the
// previous repetition's writes. One external acquire precedes the first and
// one release follows the last, so the per-submission cost is paid once.
// Other contracts match loom_cmd_program_hal_command_buffer_create.
iree_status_t loom_cmd_program_hal_command_buffer_create_repeated(
    const iree_hal_queue_family_t* queue_family,
    iree_hal_command_buffer_mode_t mode, const loom_cmd_program_t* program,
    iree_host_size_t binding_capacity, iree_host_size_t repetition_count,
    const loom_cmd_program_hal_repetition_t* repetitions,
    iree_host_size_t fixed_buffer_count, iree_host_size_t entry_count,
    const loom_cmd_program_hal_entry_t* entries,
    iree_allocator_t scratch_allocator,
    iree_hal_command_buffer_t** out_command_buffer);

// One distinct program recorded by
// loom_cmd_program_hal_command_buffer_create_sequence.
typedef struct loom_cmd_program_hal_sequence_element_t {
  // Parsed program, borrowed only while recording.
  const loom_cmd_program_t* program;
  // Number of fixed roots; must match the program's requirements.
  iree_host_size_t fixed_buffer_count;
  // Fixed roots in the program's dense requirement order.
  const iree_hal_buffer_binding_t* fixed_bindings;
  // Binding-table slot added to every rebindable root index of this program.
  uint32_t binding_table_base;
  // Number of entries; must match the program's requirements.
  iree_host_size_t entry_count;
  // Program-local entries in dense requirement order.
  const loom_cmd_program_hal_entry_t* entries;
} loom_cmd_program_hal_sequence_element_t;

// Records |element_count| complete programs, in order, into one reusable HAL
// command buffer so that one queue submission executes all of them. Each
// program keeps its own fixed roots, entries, push constants and rebindable
// slots [binding_table_base, binding_table_base + rebindable_binding_count);
// slot ranges may not overlap and |binding_capacity| covers all of them.
// Before the first wave of every later program the recording places a full
// execution and memory barrier from all command-process, dispatch and transfer
// work to the same stages with every access scope, so each program observes
// all writes of the programs before it exactly as a separately submitted
// command buffer would. One external acquire precedes the first program and
// one release follows the last. Other contracts match
// loom_cmd_program_hal_command_buffer_create.
iree_status_t loom_cmd_program_hal_command_buffer_create_sequence(
    const iree_hal_queue_family_t* queue_family,
    iree_hal_command_buffer_mode_t mode, iree_host_size_t binding_capacity,
    iree_host_size_t element_count,
    const loom_cmd_program_hal_sequence_element_t* elements,
    iree_allocator_t scratch_allocator,
    iree_hal_command_buffer_t** out_command_buffer);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_COMMAND_HAL_COMMAND_BUFFER_H_
