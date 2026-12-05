// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Prepared HAL execution for check.scenario command-program subjects.

#ifndef LOOM_TOOLING_EXECUTION_HAL_SCENARIO_COMMAND_PROGRAM_H_
#define LOOM_TOOLING_EXECUTION_HAL_SCENARIO_COMMAND_PROGRAM_H_

#include "loom/tooling/execution/hal/scenario_profile.h"

#ifdef __cplusplus
extern "C" {
#endif

// Prepares one command-program subject against |profile|'s live HAL device.
iree_status_t loom_run_hal_testbench_command_scenario_product_prepare(
    loom_run_hal_testbench_scenario_profile_t* profile,
    const loom_testbench_invocation_plan_t* invocation,
    const loom_testbench_value_table_t* configuration,
    iree_allocator_t host_allocator,
    loom_testbench_prepared_product_t* out_product);

// Observes one published kernel request before it is compiled and loaded.
typedef iree_status_t(IREE_API_PTR* loom_run_hal_command_request_observer_fn_t)(
    void* user_data, const loomc_request_t* request);

typedef struct loom_run_hal_command_request_observer_t {
  // Optional callback, or NULL when requests are not observed.
  loom_run_hal_command_request_observer_fn_t fn;
  // Caller-owned context passed to |fn|.
  void* user_data;
} loom_run_hal_command_request_observer_t;

typedef struct loom_run_hal_testbench_case_command_product_options_t {
  // Source-order ordinal of the check.case in the profile module's plan.
  iree_host_size_t case_index;
  // check.case operation recorded as the product subject's declaring op.
  const loom_op_t* case_op;
  // Concrete case sample projected into the command program.
  loom_testbench_case_sample_t sample;
  // Optional materialized |sample| supplying parameters and host-computed
  // launch scalars; see loom_testbench_case_command_program_build.
  const loom_testbench_value_table_t* known_values;
  // Optional observer of each published kernel request.
  loom_run_hal_command_request_observer_t request_observer;
} loom_run_hal_testbench_case_command_product_options_t;

// Prepares the class-specialized command product for one check.case sample
// against |profile|'s live HAL device.
//
// Every kernel launch of the sample becomes one generated command program whose
// bindings are the case storage roots, stated aligned to the device pool's
// minimum allocation alignment. The ordinary command product builder classifies
// providers and publishes the same kernel requests a served program publishes;
// each is compiled for the live target. The profile module is unchanged.
//
// The product executes and benchmarks like a command scenario product. Its
// subject, returned by loom_run_hal_testbench_case_command_product_subject,
// lists the storage-root value IDs each call supplies in binding order.
iree_status_t loom_run_hal_testbench_case_command_product_prepare(
    loom_run_hal_testbench_scenario_profile_t* profile,
    const loom_run_hal_testbench_case_command_product_options_t* options,
    iree_allocator_t host_allocator,
    loom_testbench_prepared_product_t* out_product);

// Returns the synthesized subject of a check.case command product and the case
// scalar value IDs frozen into it, or NULL for any other product.
const loom_testbench_invocation_plan_t*
loom_run_hal_testbench_case_command_product_subject(
    const loom_testbench_prepared_product_t* prepared_product,
    const loom_value_id_t** out_scalar_value_ids,
    iree_host_size_t* out_scalar_count);

// Returns true when |prepared_product| is a command scenario product.
bool loom_run_hal_testbench_is_command_scenario_product(
    const loom_testbench_prepared_product_t* prepared_product);

// Benchmarks complete command-program calls over independent physical slots.
iree_status_t loom_run_hal_testbench_benchmark_command_scenario_product(
    const loom_testbench_prepared_product_t* prepared_product,
    const loom_testbench_invocation_plan_t* invocation,
    iree_host_size_t call_count, loom_testbench_product_call_t* calls,
    const loom_run_hal_benchmark_options_t* options,
    iree_allocator_t host_allocator,
    loom_run_hal_testbench_scenario_benchmark_result_t* out_result);

// Reports the authored input layout of one command-program call.
iree_status_t loom_run_hal_testbench_query_command_scenario_input_layout(
    const loom_testbench_prepared_product_t* prepared_product,
    const loom_testbench_invocation_plan_t* invocation,
    loom_testbench_product_call_t* call,
    loom_run_hal_testbench_scenario_input_layout_t* out_layout);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TOOLING_EXECUTION_HAL_SCENARIO_COMMAND_PROGRAM_H_
