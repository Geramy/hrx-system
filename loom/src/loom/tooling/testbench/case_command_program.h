// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Projection of one concrete check.case sample into a command program.

#ifndef LOOM_TOOLING_TESTBENCH_CASE_COMMAND_PROGRAM_H_
#define LOOM_TOOLING_TESTBENCH_CASE_COMMAND_PROGRAM_H_

#include "iree/base/api.h"
#include "loom/ops/builder.h"
#include "loom/tooling/testbench/testbench.h"
#include "loom/tooling/testbench/value_materializer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_testbench_case_command_program_t {
  // Generated private command.def symbol.
  loom_symbol_ref_t root_ref;
  // Case value IDs providing storage for command bindings in signature order.
  // Tensor aliases are represented by their ultimate authored storage root.
  // Storage is owned by the mutated module and remains valid until module free.
  const loom_value_id_t* binding_value_ids;
  // Number of entries in |binding_value_ids|.
  iree_host_size_t binding_count;
  // Case scalar value IDs frozen into the program as constants, in first-use
  // order. Storage is owned by the mutated module like |binding_value_ids|.
  const loom_value_id_t* scalar_value_ids;
  // Number of entries in |scalar_value_ids|.
  iree_host_size_t scalar_count;
} loom_testbench_case_command_program_t;

// Appends a private command program representing every kernel launch in one
// concrete check.case sample.
//
// |module_plan| and |case_plan| must have been planned from |module| before
// this call. Sampled parameters and scalar literals required by launch operands
// or dependent types become constants. Shaped case values consume the
// planner's canonical storage identities to become buffer bindings. Launches
// consume the plan's balanced schedule events, preserving the exact authored
// serial and concurrent structure.
//
// Without |known_values|, sampled parameters and literals are the only scalar
// sources: scalar values produced by generators or invocations are not
// available to host-only planning, and a launch that consumes one fails at that
// operand instead of compiling with an invented value.
//
// |known_values| is an optional table holding the materialized |sample| after
// its host invocations ran. Parameters and host-computed scalars then come from
// the table, so the program freezes exactly the values the sample executes
// with; literals keep their authored attribute. Value IDs in the table must
// name the same values as in |module| (a clone preserves them).
//
// A nonzero |minimum_binding_alignment| is the power-of-two alignment the
// caller's allocator guarantees for every binding it supplies; the program
// states it on each binding so launches specialize on it. Zero states nothing.
iree_status_t loom_testbench_case_command_program_build(
    loom_module_t* module, const loom_testbench_module_plan_t* module_plan,
    const loom_testbench_case_plan_t* case_plan,
    loom_testbench_case_sample_t sample,
    const loom_testbench_value_table_t* known_values,
    uint64_t minimum_binding_alignment,
    loom_testbench_case_command_program_t* out_program);

// Builds a constant of scalar |type| holding the materialized scalar |value|.
// Floating-point values keep their exact bits through an integer bitcast.
iree_status_t loom_testbench_scalar_constant_build(
    loom_builder_t* builder, loom_type_t type,
    const loom_testbench_value_t* value, loom_location_id_t location,
    loom_value_id_t* out_value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TOOLING_TESTBENCH_CASE_COMMAND_PROGRAM_H_
