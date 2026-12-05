// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tools/loom-benchmark/case_product.h"

#include <inttypes.h>
#include <string.h>

#include "loom/tooling/execution/hal/scenario_command_program.h"
#include "loom/tooling/io/file.h"
#include "loomc/interop.h"

static void loom_benchmark_case_product_release(
    loom_testbench_prepared_product_t* product) {
  if (product->destroy != NULL) {
    product->destroy(product->user_data);
  }
  *product = (loom_testbench_prepared_product_t){0};
}

iree_status_t loom_benchmark_case_products_initialize(
    loom_benchmark_hal_context_t* hal_context,
    const loom_benchmark_hal_compilation_options_t* compilation,
    const loom_benchmark_run_identity_t* run, iree_string_view_t target,
    const loom_testbench_case_plan_t* case_plan, iree_host_size_t case_index,
    iree_allocator_t host_allocator,
    loom_benchmark_case_products_t* out_products) {
  *out_products = (loom_benchmark_case_products_t){
      .host_allocator = host_allocator,
      .hal_context = hal_context,
      .run = run,
      .case_plan = case_plan,
      .case_index = case_index,
  };
  loom_run_hal_testbench_actual_provider_options_t provider_options;
  loom_benchmark_hal_provider_options_initialize(
      hal_context, compilation, /*invocation=*/NULL,
      compilation->result_callback, &provider_options);
  loom_run_hal_testbench_scenario_profile_initialize(
      iree_string_view_is_empty(target) ? hal_context->execution.driver_name
                                        : target,
      &provider_options,
      compilation->source_table,
      (loom_diagnostic_sink_t){.fn = loom_diagnostic_stderr_sink},
      &out_products->profile);

  iree_host_size_t input_count = 0;
  for (iree_host_size_t i = 0; i < case_plan->kernel_launch_count; ++i) {
    if (!iree_host_size_checked_add(input_count,
                                    case_plan->kernel_launches[i]->input_count,
                                    &input_count)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "case launch input count overflowed");
    }
  }
  if (input_count != 0) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        host_allocator, input_count,
        sizeof(*out_products->launch_input_value_ids),
        (void**)&out_products->launch_input_value_ids));
  }
  iree_host_size_t offset = 0;
  for (iree_host_size_t i = 0; i < case_plan->kernel_launch_count; ++i) {
    const loom_testbench_invocation_plan_t* launch =
        case_plan->kernel_launches[i];
    if (launch->input_count != 0) {
      memcpy(&out_products->launch_input_value_ids[offset],
             launch->input_value_ids,
             launch->input_count * sizeof(*launch->input_value_ids));
      offset += launch->input_count;
    }
  }
  out_products->launch_input_count = input_count;
  return iree_ok_status();
}

void loom_benchmark_case_products_deinitialize(
    loom_benchmark_case_products_t* products) {
  if (products == NULL) {
    return;
  }
  for (iree_host_size_t i = products->entry_count; i > 0; --i) {
    loom_benchmark_case_product_entry_t* entry = &products->entries[i - 1];
    loom_benchmark_case_product_release(&entry->product);
    iree_allocator_free(products->host_allocator, entry->scalar_values);
  }
  iree_allocator_free(products->host_allocator, products->entries);
  iree_allocator_free(products->host_allocator,
                      products->launch_input_value_ids);
  *products = (loom_benchmark_case_products_t){0};
}

static bool loom_benchmark_scalar_values_equal(const iree_tooling_value_t* lhs,
                                               const iree_tooling_value_t* rhs) {
  if (lhs->kind != rhs->kind) {
    return false;
  }
  switch (lhs->kind) {
    case IREE_TOOLING_VALUE_KIND_I32:
      return lhs->storage.i32 == rhs->storage.i32;
    case IREE_TOOLING_VALUE_KIND_U32:
    case IREE_TOOLING_VALUE_KIND_RAW_U32:
      return lhs->storage.u32 == rhs->storage.u32;
    case IREE_TOOLING_VALUE_KIND_I64:
      return lhs->storage.i64 == rhs->storage.i64;
    case IREE_TOOLING_VALUE_KIND_U64:
      return lhs->storage.u64 == rhs->storage.u64;
    case IREE_TOOLING_VALUE_KIND_F32:
      return memcmp(&lhs->storage.f32, &rhs->storage.f32,
                    sizeof(lhs->storage.f32)) == 0;
    case IREE_TOOLING_VALUE_KIND_F64:
      return memcmp(&lhs->storage.f64, &rhs->storage.f64,
                    sizeof(lhs->storage.f64)) == 0;
    default:
      return false;
  }
}

static iree_status_t loom_benchmark_case_products_lookup_scalar(
    const loom_testbench_value_table_t* table, loom_value_id_t value_id,
    const iree_tooling_value_t** out_value) {
  const loom_testbench_value_t* value = NULL;
  IREE_RETURN_IF_ERROR(
      loom_testbench_value_table_lookup_borrow(table, value_id, &value));
  if (!loom_testbench_value_is_scalar(value)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "case product scalar %u is not a scalar value",
                            (unsigned)value_id);
  }
  *out_value = &value->scalar;
  return iree_ok_status();
}

static iree_status_t loom_benchmark_case_products_entry_matches(
    const loom_benchmark_case_product_entry_t* entry,
    const loom_testbench_value_table_t* table, bool* out_matches) {
  *out_matches = false;
  for (iree_host_size_t i = 0; i < entry->scalar_count; ++i) {
    const iree_tooling_value_t* value = NULL;
    IREE_RETURN_IF_ERROR(loom_benchmark_case_products_lookup_scalar(
        table, entry->scalar_value_ids[i], &value));
    if (!loom_benchmark_scalar_values_equal(value, &entry->scalar_values[i])) {
      return iree_ok_status();
    }
  }
  *out_matches = true;
  return iree_ok_status();
}

// Writes each timed kernel request beside the --compile-only captures so the
// two can be compared byte for byte.
static iree_status_t loom_benchmark_case_products_observe_request(
    void* user_data, const loomc_request_t* request) {
  loom_benchmark_case_products_t* products =
      (loom_benchmark_case_products_t*)user_data;
  loom_benchmark_artifact_bundle_t* bundle =
      products->hal_context->artifact_bundle;
  if (!loom_benchmark_artifact_bundle_wants_debug_artifacts(bundle)) {
    return iree_ok_status();
  }
  const loomc_byte_span_t contents =
      loomc_source_contents(loomc_request_source(request));
  iree_string_builder_t leaf;
  iree_string_builder_initialize(products->host_allocator, &leaf);
  iree_status_t status = loom_benchmark_append_sanitized_path_component(
      products->run->run_id, &leaf);
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_format(
        &leaf, "_timed-case%04" PRIhsz "-r%04" PRIhsz ".loombc",
        products->case_index, products->request_ordinal++);
  }
  char* path = NULL;
  if (iree_status_is_ok(status)) {
    status = loom_tooling_file_path_join(bundle->compile_request_dir,
                                         iree_string_builder_view(&leaf),
                                         products->host_allocator, &path);
  }
  if (iree_status_is_ok(status)) {
    status = loom_tooling_create_parent_directory(iree_make_cstring_view(path),
                                                  products->host_allocator);
  }
  if (iree_status_is_ok(status)) {
    status = loom_tooling_write_output_file(
        iree_make_cstring_view(path),
        iree_make_string_view((const char*)contents.data, contents.data_length),
        products->host_allocator);
  }
  if (iree_status_is_ok(status)) {
    status = loom_benchmark_artifact_bundle_record_file(
        bundle, LOOM_BENCHMARK_BUNDLE_FILE_COMPILE_REQUEST,
        iree_make_cstring_view(path));
  }
  iree_allocator_free(products->host_allocator, path);
  iree_string_builder_deinitialize(&leaf);
  return status;
}

static iree_status_t loom_benchmark_case_products_prepare_entry(
    loom_benchmark_case_products_t* products, loom_testbench_case_sample_t sample,
    const loom_testbench_value_table_t* table,
    loom_benchmark_case_product_entry_t* out_entry) {
  *out_entry = (loom_benchmark_case_product_entry_t){0};
  const loom_run_hal_testbench_case_command_product_options_t options = {
      .case_index = products->case_index,
      .case_op = products->case_plan->op,
      .sample = sample,
      .known_values = table,
      .request_observer =
          {
              .fn = loom_benchmark_case_products_observe_request,
              .user_data = products,
          },
  };
  IREE_RETURN_IF_ERROR(loom_run_hal_testbench_case_command_product_prepare(
      &products->profile, &options, products->host_allocator,
      &out_entry->product));
  out_entry->subject = loom_run_hal_testbench_case_command_product_subject(
      &out_entry->product, &out_entry->scalar_value_ids,
      &out_entry->scalar_count);
  iree_status_t status = iree_ok_status();
  if (out_entry->scalar_count != 0) {
    status = iree_allocator_malloc_array(
        products->host_allocator, out_entry->scalar_count,
        sizeof(*out_entry->scalar_values), (void**)&out_entry->scalar_values);
  }
  for (iree_host_size_t i = 0;
       iree_status_is_ok(status) && i < out_entry->scalar_count; ++i) {
    const iree_tooling_value_t* value = NULL;
    status = loom_benchmark_case_products_lookup_scalar(
        table, out_entry->scalar_value_ids[i], &value);
    if (iree_status_is_ok(status)) {
      out_entry->scalar_values[i] = *value;
    }
  }
  if (!iree_status_is_ok(status)) {
    loom_benchmark_case_product_release(&out_entry->product);
    iree_allocator_free(products->host_allocator, out_entry->scalar_values);
    *out_entry = (loom_benchmark_case_product_entry_t){0};
  }
  return status;
}

iree_status_t loom_benchmark_case_products_resolve(
    loom_benchmark_case_products_t* products, loom_testbench_case_sample_t sample,
    const loom_testbench_value_table_t* table,
    const loom_benchmark_case_product_entry_t** out_entry) {
  *out_entry = NULL;
  for (iree_host_size_t i = 0; i < products->entry_count; ++i) {
    bool matches = false;
    IREE_RETURN_IF_ERROR(loom_benchmark_case_products_entry_matches(
        &products->entries[i], table, &matches));
    if (matches) {
      *out_entry = &products->entries[i];
      return iree_ok_status();
    }
  }
  if (products->entry_count == products->entry_capacity) {
    const iree_host_size_t new_capacity = iree_max(products->entry_capacity * 2, 2);
    IREE_RETURN_IF_ERROR(iree_allocator_realloc_array(
        products->host_allocator, new_capacity, sizeof(*products->entries),
        (void**)&products->entries));
    products->entry_capacity = new_capacity;
  }
  loom_benchmark_case_product_entry_t* entry =
      &products->entries[products->entry_count];
  IREE_RETURN_IF_ERROR(
      loom_benchmark_case_products_prepare_entry(products, sample, table, entry));
  ++products->entry_count;
  *out_entry = entry;
  return iree_ok_status();
}

iree_status_t loom_benchmark_case_product_call_initialize(
    const loom_benchmark_case_products_t* products,
    const loom_benchmark_case_product_entry_t* entry,
    const loom_testbench_value_table_t* table,
    loom_benchmark_case_product_call_t* out_call) {
  *out_call = (loom_benchmark_case_product_call_t){
      .host_allocator = products->host_allocator,
  };
  const loom_testbench_invocation_plan_t* subject = entry->subject;
  iree_status_t status = iree_ok_status();
  if (subject->input_count != 0) {
    status = iree_allocator_malloc_array(
        products->host_allocator, subject->input_count,
        sizeof(*out_call->arguments), (void**)&out_call->arguments);
    if (iree_status_is_ok(status)) {
      memset(out_call->arguments, 0,
             subject->input_count * sizeof(*out_call->arguments));
    }
  }
  for (iree_host_size_t i = 0;
       iree_status_is_ok(status) && i < subject->input_count; ++i) {
    status = loom_testbench_value_table_lookup_retain(
        table, subject->input_value_ids[i], &out_call->arguments[i]);
    if (iree_status_is_ok(status)) {
      ++out_call->argument_count;
    }
    const loom_testbench_value_t* argument = &out_call->arguments[i];
    if (iree_status_is_ok(status) &&
        (!loom_testbench_value_is_buffer(argument) ||
         argument->buffer.byte_offset != 0)) {
      status = iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "case '@%.*s' storage root %u is not a buffer at offset zero of its "
          "allocation, so the command program cannot bind it; use "
          "--case-product=generic",
          (int)products->case_plan->name.size, products->case_plan->name.data,
          (unsigned)subject->input_value_ids[i]);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_testbench_value_table_resolve_buffer_footprint(
        table, products->launch_input_count, products->launch_input_value_ids,
        &out_call->call.input_footprint);
  }
  if (iree_status_is_ok(status)) {
    out_call->call.arguments = out_call->arguments;
  } else {
    loom_benchmark_case_product_call_deinitialize(out_call);
  }
  return status;
}

void loom_benchmark_case_product_call_deinitialize(
    loom_benchmark_case_product_call_t* call) {
  for (iree_host_size_t i = 0; i < call->argument_count; ++i) {
    loom_testbench_value_deinitialize(&call->arguments[i]);
  }
  iree_allocator_free(call->host_allocator, call->arguments);
  *call = (loom_benchmark_case_product_call_t){0};
}

static iree_status_t loom_benchmark_case_products_invoke_sequence(
    void* user_data, iree_host_size_t execution_index,
    iree_host_size_t invocation_count,
    const loom_testbench_prepared_invocation_t* invocations,
    loom_testbench_value_table_t* table) {
  (void)execution_index;
  loom_benchmark_case_products_t* products =
      (loom_benchmark_case_products_t*)user_data;
  const loom_testbench_case_plan_t* case_plan = products->case_plan;
  bool complete = invocation_count == case_plan->kernel_launch_count;
  for (iree_host_size_t i = 0; complete && i < invocation_count; ++i) {
    complete = invocations[i].plan == case_plan->kernel_launches[i];
  }
  if (!complete) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "case '@%.*s' runs %" PRIhsz " of its %" PRIhsz
        " kernel launches without an intervening host invocation; the "
        "specialized product executes all launches of a sample as one command "
        "program. Use --case-product=generic",
        (int)case_plan->name.size, case_plan->name.data, invocation_count,
        case_plan->kernel_launch_count);
  }
  const loom_benchmark_case_product_entry_t* entry = NULL;
  IREE_RETURN_IF_ERROR(
      loom_benchmark_case_products_resolve(
          products, (loom_testbench_case_sample_t){0}, table, &entry));
  loom_benchmark_case_product_call_t call = {0};
  IREE_RETURN_IF_ERROR(
      loom_benchmark_case_product_call_initialize(products, entry, table, &call));
  iree_status_t status = entry->product.vtable->execute(
      entry->product.user_data, entry->subject, 1, &call.call);
  loom_benchmark_case_product_call_deinitialize(&call);
  return status;
}

loom_testbench_invocation_provider_t loom_benchmark_case_products_provider(
    loom_benchmark_case_products_t* products) {
  return (loom_testbench_invocation_provider_t){
      .invoke_sequence = loom_benchmark_case_products_invoke_sequence,
      .user_data = products,
  };
}
