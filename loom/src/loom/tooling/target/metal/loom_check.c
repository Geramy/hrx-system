// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tooling/target/metal/loom_check.h"

#include "loom/tools/loom-check/compile.h"
#include "loomc/iree.h"

static bool loom_metal_loom_check_emit_provider_matches(
    const loom_check_emit_provider_t* provider,
    iree_string_view_t target_name) {
  return iree_string_view_equal(target_name, IREE_SV("metallib"));
}

static iree_status_t loom_metal_loom_check_emit_provider_check_requirements(
    const loom_check_emit_provider_t* provider,
    const loom_test_case_t* test_case, iree_string_view_t target_options,
    loom_check_result_t* result, bool* out_continue_execution) {
  *out_continue_execution = true;
  if (!iree_string_view_is_empty(target_options)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "metallib does not accept options");
  }
  return iree_ok_status();
}

// Appends the text records that precede the metallib payload: the container
// version line and the per-export dispatch metadata the Metal HAL parses. The
// AIR library itself is binary and is covered by device tests.
static iree_status_t loom_metal_loom_check_append_container_records(
    iree_const_byte_span_t contents, iree_string_builder_t* output) {
  iree_string_view_t remaining =
      iree_make_string_view((const char*)contents.data, contents.data_length);
  const iree_host_size_t library_offset =
      iree_string_view_find(remaining, IREE_SV("MTLB"), 0);
  if (library_offset == IREE_STRING_VIEW_NPOS) {
    return iree_make_status(IREE_STATUS_DATA_LOSS,
                            "Metal artifact has no metallib payload");
  }
  remaining = iree_string_view_substr(remaining, 0, library_offset);
  while (!iree_string_view_is_empty(remaining)) {
    iree_string_view_t line = iree_string_view_empty();
    iree_string_view_split(remaining, '\n', &line, &remaining);
    // Fixture expectations treat `//` lines as comments; print the records.
    if (!iree_string_view_consume_prefix(&line, IREE_SV("// "))) {
      continue;
    }
    IREE_RETURN_IF_ERROR(iree_string_builder_append_string(output, line));
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "\n"));
  }
  return iree_ok_status();
}

static iree_status_t loom_metal_loom_check_emit_provider_execute(
    const loom_check_emit_provider_t* provider,
    const loom_check_emit_provider_request_t* request) {
  const loom_check_compile_artifact_options_t compile_options = {
      .artifact_format = IREE_SV("metallib"),
      // The metallib emitter consumes CFG Low; fixtures are source modules.
      .lower_source_to_low = true,
      .control_flow_lowering = LOOMC_TARGET_CONTROL_FLOW_LOWERING_CFG,
  };
  loomc_result_t* compile_result = NULL;
  iree_status_t status =
      loom_check_compile_artifact(request, &compile_options, &compile_result);
  const loomc_artifact_t* artifact = NULL;
  if (iree_status_is_ok(status) && compile_result != NULL) {
    status = loom_check_compile_select_artifact(
        compile_result, LOOMC_ARTIFACT_KIND_EXECUTABLE,
        compile_options.artifact_format, &artifact);
  }
  loomc_source_t* artifact_source = NULL;
  if (iree_status_is_ok(status) && artifact != NULL) {
    status = iree_status_from_loomc(loomc_artifact_create_source(
        artifact, LOOMC_SOURCE_FORMAT_UNKNOWN,
        loomc_allocator_from_iree(request->host_allocator), &artifact_source));
  }
  loomc_result_release(compile_result);
  if (iree_status_is_ok(status) && artifact_source != NULL) {
    const loomc_byte_span_t contents = loomc_source_contents(artifact_source);
    status = loom_metal_loom_check_append_container_records(
        iree_make_const_byte_span(contents.data, contents.data_length),
        &request->result->actual_output);
  }
  loomc_source_release(artifact_source);
  return status;
}

static iree_status_t loom_metal_loom_check_emit_provider_append_names(
    const loom_check_emit_provider_t* provider,
    iree_string_builder_t* builder) {
  return iree_string_builder_append_cstring(builder, "metallib");
}

const loom_check_emit_provider_t loom_metal_loom_check_emit_provider = {
    .name = IREE_SVL("metal"),
    .match = loom_metal_loom_check_emit_provider_matches,
    .check_requirements =
        loom_metal_loom_check_emit_provider_check_requirements,
    .execute = loom_metal_loom_check_emit_provider_execute,
    .append_names = loom_metal_loom_check_emit_provider_append_names,
};
