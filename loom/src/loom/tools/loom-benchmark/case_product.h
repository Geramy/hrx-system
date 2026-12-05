// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Class-specialized command products executing HAL check.case samples.

#ifndef LOOM_TOOLS_LOOM_BENCHMARK_CASE_PRODUCT_H_
#define LOOM_TOOLS_LOOM_BENCHMARK_CASE_PRODUCT_H_

#include "iree/base/api.h"
#include "loom/tooling/execution/hal/scenario_profile.h"
#include "loom/tooling/testbench/invocation.h"
#include "loom/tooling/testbench/scenario/executor.h"
#include "loom/tools/loom-benchmark/hal_actual.h"
#include "loom/tools/loom-benchmark/model.h"
#include "loom/tools/loom-benchmark/output.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_benchmark_case_product_entry_t {
  // Prepared command product for one set of frozen scalar values.
  loom_testbench_prepared_product_t product;
  // Product subject listing the storage roots each call binds.
  const loom_testbench_invocation_plan_t* subject;
  // Case scalar value IDs frozen into |product|, borrowed from it.
  const loom_value_id_t* scalar_value_ids;
  // Scalar values frozen into |product|, parallel to |scalar_value_ids|.
  iree_tooling_value_t* scalar_values;
  // Number of entries in |scalar_value_ids| and |scalar_values|.
  iree_host_size_t scalar_count;
} loom_benchmark_case_product_entry_t;

typedef struct loom_benchmark_case_products_t {
  // Host allocator owning entries and scratch arrays.
  iree_allocator_t host_allocator;
  // Shared HAL context and optional artifact bundle.
  loom_benchmark_hal_context_t* hal_context;
  // Run identity used to name debug request artifacts.
  const loom_benchmark_run_identity_t* run;
  // Case whose samples the products execute.
  const loom_testbench_case_plan_t* case_plan;
  // Source-order ordinal of |case_plan|.
  iree_host_size_t case_index;
  // HAL profile compiling every product against the live device.
  loom_run_hal_testbench_scenario_profile_t profile;
  // Every kernel launch input in source order; their union is the reachable
  // input footprint of one call.
  loom_value_id_t* launch_input_value_ids;
  // Number of entries in |launch_input_value_ids|.
  iree_host_size_t launch_input_count;
  // Products prepared so far, one per distinct frozen scalar set.
  loom_benchmark_case_product_entry_t* entries;
  // Number of populated entries in |entries|.
  iree_host_size_t entry_count;
  // Allocated entries in |entries|.
  iree_host_size_t entry_capacity;
  // Next ordinal used to name debug request artifacts.
  iree_host_size_t request_ordinal;
} loom_benchmark_case_products_t;

typedef struct loom_benchmark_case_product_call_t {
  // Product call borrowing |arguments|.
  loom_testbench_product_call_t call;
  // Retained storage-root values in subject binding order.
  loom_testbench_value_t* arguments;
  // Number of entries in |arguments|.
  iree_host_size_t argument_count;
  // Host allocator owning |arguments|.
  iree_allocator_t host_allocator;
} loom_benchmark_case_product_call_t;

// Initializes an empty product cache for |case_plan|. |target| names the
// profile, or is empty to use the HAL driver name.
iree_status_t loom_benchmark_case_products_initialize(
    loom_benchmark_hal_context_t* hal_context,
    const loom_benchmark_hal_compilation_options_t* compilation,
    const loom_benchmark_run_identity_t* run, iree_string_view_t target,
    const loom_testbench_case_plan_t* case_plan, iree_host_size_t case_index,
    iree_allocator_t host_allocator, loom_benchmark_case_products_t* out_products);

// Releases every prepared product.
void loom_benchmark_case_products_deinitialize(
    loom_benchmark_case_products_t* products);

// Returns the product whose frozen scalars equal their values in |table|,
// preparing one from the materialized |sample| on first use.
//
// |table| holds |sample| materialized with the host invocations before its
// first kernel launch run. Products are keyed by the scalar values they freeze,
// so every execution of an equal sample reuses one compiled product. |sample|
// only names the generated command program.
iree_status_t loom_benchmark_case_products_resolve(
    loom_benchmark_case_products_t* products, loom_testbench_case_sample_t sample,
    const loom_testbench_value_table_t* table,
    const loom_benchmark_case_product_entry_t** out_entry);

// Builds one product call from the storage roots materialized in |table|.
//
// Each root must be a buffer at offset zero of its allocation, so the alignment
// the command program states holds for the supplied binding. The call's input
// footprint is the union of every kernel launch input.
iree_status_t loom_benchmark_case_product_call_initialize(
    const loom_benchmark_case_products_t* products,
    const loom_benchmark_case_product_entry_t* entry,
    const loom_testbench_value_table_t* table,
    loom_benchmark_case_product_call_t* out_call);

// Releases values retained by |call|.
void loom_benchmark_case_product_call_deinitialize(
    loom_benchmark_case_product_call_t* call);

// Returns a kernel-launch provider executing every launch of one sample as one
// call of its product. Launches of the case must form one contiguous span.
loom_testbench_invocation_provider_t loom_benchmark_case_products_provider(
    loom_benchmark_case_products_t* products);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TOOLS_LOOM_BENCHMARK_CASE_PRODUCT_H_
