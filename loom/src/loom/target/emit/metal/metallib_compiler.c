// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/metal/metallib_compiler.h"

#include <string.h>

#include "loom/analysis/symbol_facts.h"
#include "loom/codegen/low/diagnostics.h"
#include "loom/codegen/low/function.h"
#include "loom/codegen/low/target_binding.h"
#include "loom/error/emitter.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/metal/facts.h"
#include "loom/target/arch/metal/ops/ops.h"
#include "loom/target/arch/metal/provider.h"
#include "loom/target/artifact_diagnostics.h"
#include "loom/target/emit/metal/air_kernel.h"
#include "loom/target/emit/metal/air_module.h"
#include "loom/target/emit/metal/metallib.h"
#include "loom/target/function_version.h"
#include "loom/target/reporting/artifact_manifest_collect.h"
#include "loom/target/types.h"

// One kernel emitted into the executable.
typedef struct loom_metal_metallib_kernel_t {
  loom_op_t* function_op;
  iree_string_view_t export_name;
  const loom_target_facts_t* target_facts;
} loom_metal_metallib_kernel_t;

typedef struct loom_metal_metallib_program_t {
  loom_metal_metallib_kernel_t* kernels;
  iree_host_size_t kernel_count;
  const loom_target_bundle_t* target_bundle;
} loom_metal_metallib_program_t;

// Returns true for a non-kernel Low function without an entry ABI: a callee
// emitted as an AIR function that kernels and other callees call.
static bool loom_metal_metallib_is_callee(const loom_op_t* function_op) {
  return loom_low_func_def_isa(function_op) &&
         loom_low_func_def_abi(function_op) == LOOM_TARGET_ABI_UNKNOWN;
}

// Per-symbol emission context shared by callees and kernels.
typedef struct loom_metal_metallib_function_context_t {
  loom_diagnostic_export_scope_t diagnostic_scope;
  iree_diagnostic_emitter_t emitter;
  loom_low_resolved_target_t target;
} loom_metal_metallib_function_context_t;

// Resolves the Low target of |function_op|. Leaves |out_context->target|
// without a descriptor set after a diagnostic.
static iree_status_t loom_metal_metallib_resolve_function(
    const loom_target_emit_request_t* request,
    const loom_target_function_version_snapshot_t* function_versions,
    loom_symbol_fact_table_t* symbol_facts, iree_host_size_t symbol_index,
    loom_op_t* function_op,
    loom_metal_metallib_function_context_t* out_context) {
  const loom_target_function_version_t* function_version =
      loom_target_function_version_snapshot_at(function_versions,
                                               (loom_symbol_id_t)symbol_index);
  const loom_target_facts_t* function_facts =
      function_version ? function_version->function_target_facts : NULL;
  out_context->diagnostic_scope = (loom_diagnostic_export_scope_t){
      .export_name = loom_target_facts_export_name(function_facts),
      .target = request->diagnostic_emitter,
  };
  out_context->emitter =
      loom_diagnostic_export_scope_emitter(&out_context->diagnostic_scope);
  out_context->target = (loom_low_resolved_target_t){0};
  return loom_low_resolve_function_target(
      request->module, symbol_facts, function_op, function_facts,
      request->low_descriptor_registry, out_context->emitter,
      &out_context->target);
}

// Emits every callee and kernel of |request->module| into |air_module| and
// the kernels' dispatch records into |metadata|. Callee functions are defined
// before any body is emitted so calls may reach callees in any order. Leaves
// |*out_accepted| false after a diagnostic.
static iree_status_t loom_metal_metallib_emit_kernels(
    const loom_target_emit_request_t* request,
    loom_metal_air_module_t* air_module, iree_string_builder_t* metadata,
    loom_metal_metallib_program_t* out_program, bool* out_accepted) {
  *out_accepted = false;
  loom_module_t* module = request->module;
  iree_arena_allocator_t* arena = request->scratch_arena;
  loom_target_function_version_snapshot_t function_versions;
  IREE_RETURN_IF_ERROR(loom_target_function_version_snapshot_build(
      module, request->function_versions, arena, &function_versions));
  loom_symbol_fact_table_t symbol_facts;
  loom_symbol_fact_table_initialize(&symbol_facts, arena);

  const iree_host_size_t symbol_count = module->symbols.count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, iree_max(1, symbol_count), sizeof(*out_program->kernels),
      (void**)&out_program->kernels));
  loom_metal_air_value_t* functions = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, iree_max(1, symbol_count),
                                sizeof(*functions), (void**)&functions));
  memset(functions, 0, iree_max(1, symbol_count) * sizeof(*functions));
  const loom_low_descriptor_set_t** callee_descriptor_sets = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, iree_max(1, symbol_count), sizeof(*callee_descriptor_sets),
      (void**)&callee_descriptor_sets));

  // Define every callee's AIR function.
  for (iree_host_size_t symbol_index = 0; symbol_index < symbol_count;
       ++symbol_index) {
    loom_op_t* function_op = module->symbols.entries[symbol_index].defining_op;
    if (function_op == NULL) continue;
    const bool is_kernel = loom_low_kernel_def_isa(function_op);
    if (is_kernel || (!loom_low_func_def_isa(function_op) &&
                      !loom_low_func_decl_isa(function_op))) {
      continue;
    }
    loom_metal_metallib_function_context_t context;
    IREE_RETURN_IF_ERROR(loom_metal_metallib_resolve_function(
        request, &function_versions, &symbol_facts, symbol_index, function_op,
        &context));
    if (!loom_metal_metallib_is_callee(function_op)) {
      return loom_target_artifact_emit_requirement(
          context.emitter, function_op, IREE_SV("Metal"),
          IREE_SV("kernel entry points and callee functions defined in the "
                  "module"));
    }
    if (context.target.descriptor_set == NULL) {
      return iree_ok_status();
    }
    const loom_metal_air_kernel_options_t options = {
        .export_name = loom_string_table_get(
            &module->strings, module->symbols.entries[symbol_index].name_id),
        .descriptor_set = context.target.descriptor_set,
        .diagnostic_emitter = context.emitter,
    };
    bool accepted = false;
    IREE_RETURN_IF_ERROR(loom_metal_air_declare_function(
        module, function_op, &options, arena, air_module,
        &functions[symbol_index], &accepted));
    if (!accepted) {
      return iree_ok_status();
    }
    callee_descriptor_sets[symbol_index] = context.target.descriptor_set;
  }

  // Emit callee bodies.
  for (iree_host_size_t symbol_index = 0; symbol_index < symbol_count;
       ++symbol_index) {
    if (functions[symbol_index] == LOOM_METAL_AIR_NONE) {
      continue;
    }
    loom_op_t* function_op = module->symbols.entries[symbol_index].defining_op;
    const iree_string_view_t name = loom_string_table_get(
        &module->strings, module->symbols.entries[symbol_index].name_id);
    loom_diagnostic_export_scope_t diagnostic_scope = {
        .export_name = name,
        .target = request->diagnostic_emitter,
    };
    const loom_metal_air_kernel_options_t options = {
        .export_name = name,
        .descriptor_set = callee_descriptor_sets[symbol_index],
        .diagnostic_emitter =
            loom_diagnostic_export_scope_emitter(&diagnostic_scope),
        .functions = functions,
    };
    bool accepted = false;
    IREE_RETURN_IF_ERROR(loom_metal_air_emit_function(
        module, function_op, &options, arena, air_module,
        functions[symbol_index], &accepted));
    if (!accepted) {
      return iree_ok_status();
    }
  }

  for (iree_host_size_t symbol_index = 0; symbol_index < symbol_count;
       ++symbol_index) {
    loom_op_t* function_op = module->symbols.entries[symbol_index].defining_op;
    if (function_op == NULL || !loom_low_kernel_def_isa(function_op)) {
      continue;
    }
    loom_metal_metallib_function_context_t context;
    IREE_RETURN_IF_ERROR(loom_metal_metallib_resolve_function(
        request, &function_versions, &symbol_facts, symbol_index, function_op,
        &context));
    const loom_low_resolved_target_t target = context.target;
    if (target.descriptor_set == NULL) return iree_ok_status();
    const loom_target_bundle_t* bundle = loom_low_resolved_target_bundle(&target);
    if (bundle == NULL || bundle->snapshot->artifact_format !=
                              LOOM_TARGET_ARTIFACT_FORMAT_METALLIB) {
      return loom_target_artifact_emit_requirement(
          context.emitter, function_op, IREE_SV("Metal"),
          IREE_SV("a kernel resolved to a Metal metallib target"));
    }
    iree_string_view_t export_name = loom_target_facts_export_name(target.target_facts);
    if (iree_string_view_is_empty(export_name)) {
      export_name = loom_string_table_get(
          &module->strings, module->symbols.entries[symbol_index].name_id);
    }
    context.diagnostic_scope.export_name = export_name;

    const loom_metal_air_kernel_options_t options = {
        .export_name = export_name,
        .descriptor_set = target.descriptor_set,
        .diagnostic_emitter = context.emitter,
        .functions = functions,
    };
    bool kernel_accepted = false;
    IREE_RETURN_IF_ERROR(loom_metal_air_emit_kernel(module, function_op,
                                                    &options, arena, air_module,
                                                    metadata, &kernel_accepted));
    if (!kernel_accepted) return iree_ok_status();
    out_program->kernels[out_program->kernel_count++] =
        (loom_metal_metallib_kernel_t){
            .function_op = function_op,
            .export_name = export_name,
            .target_facts = target.target_facts,
        };
    if (out_program->target_bundle == NULL) out_program->target_bundle = bundle;
  }
  if (out_program->kernel_count == 0) {
    return loom_target_artifact_emit_requirement(
        request->diagnostic_emitter, NULL, IREE_SV("Metal"),
        IREE_SV("at least one low.kernel.def"));
  }
  *out_accepted = true;
  return iree_ok_status();
}

// Builds the executable: the metadata comment block, a NUL separator and the
// metallib container.
static iree_status_t loom_metal_metallib_build_executable(
    const loom_target_emit_request_t* request,
    loom_metal_metallib_platform_t platform,
    const loom_metal_air_module_t* air_module,
    const loom_metal_metallib_program_t* program, iree_string_view_t metadata,
    iree_byte_sequence_t** out_contents) {
  *out_contents = NULL;
  iree_byte_span_t air_file = iree_byte_span_empty();
  IREE_RETURN_IF_ERROR(loom_metal_air_module_serialize(
      air_module, request->allocator, &air_file));

  loom_metal_metallib_function_t* functions = NULL;
  iree_status_t status = iree_arena_allocate_array(
      request->scratch_arena, program->kernel_count, sizeof(*functions),
      (void**)&functions);
  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < program->kernel_count; ++i) {
      functions[i] = (loom_metal_metallib_function_t){
          .name = program->kernels[i].export_name,
          .type = LOOM_METAL_METALLIB_FUNCTION_TYPE_KERNEL,
          .module_index = 0,
      };
    }
  }
  iree_byte_span_t library = iree_byte_span_empty();
  if (iree_status_is_ok(status)) {
    const iree_const_byte_span_t modules[1] = {
        iree_make_const_byte_span(air_file.data, air_file.data_length),
    };
    status = loom_metal_metallib_build(
        loom_metal_metallib_versions_os26(platform), modules, 1, functions,
        program->kernel_count, request->allocator, &library);
  }
  iree_allocator_free(request->allocator, air_file.data);

  uint8_t* storage = NULL;
  const iree_host_size_t length = metadata.size + 1 + library.data_length;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(request->allocator, length, (void**)&storage);
  }
  if (iree_status_is_ok(status)) {
    memcpy(storage, metadata.data, metadata.size);
    storage[metadata.size] = 0;
    memcpy(storage + metadata.size + 1, library.data, library.data_length);
    iree_byte_span_t contents = iree_make_byte_span(storage, length);
    status = iree_byte_sequence_create_from_span_move(
        &contents, request->allocator, out_contents);
    if (!iree_status_is_ok(status)) {
      iree_allocator_free(request->allocator, storage);
    }
  }
  iree_allocator_free(request->allocator, library.data);
  return status;
}

static iree_status_t loom_metal_metallib_attach_artifact_metadata(
    const loom_target_emit_request_t* request,
    const loom_metal_metallib_program_t* program,
    loom_target_emit_artifact_t* artifact) {
  const bool retain_target_bundle = iree_any_bit_set(
      request->flags, LOOM_TARGET_EMIT_REQUEST_FLAG_RETAIN_TARGET_BUNDLE);
  const bool emit_artifact_manifest = request->artifact_manifest.mode !=
                                      LOOM_TARGET_ARTIFACT_MANIFEST_MODE_NONE;
  if (!retain_target_bundle && !emit_artifact_manifest) {
    return iree_ok_status();
  }
  loom_target_artifact_manifest_json_t manifest_json = {0};
  iree_byte_sequence_t* manifest_contents = NULL;
  iree_status_t status = iree_ok_status();
  if (emit_artifact_manifest) {
    loom_target_entry_t* entries = NULL;
    status = iree_arena_allocate_array(request->scratch_arena,
                                       program->kernel_count, sizeof(*entries),
                                       (void**)&entries);
    if (iree_status_is_ok(status)) {
      for (iree_host_size_t i = 0; i < program->kernel_count; ++i) {
        const loom_op_t* function_op = program->kernels[i].function_op;
        const loom_symbol_ref_t function_ref =
            loom_low_function_callee(function_op);
        entries[i] = (loom_target_entry_t){
            .func = loom_func_like_cast(request->module,
                                        (loom_op_t*)function_op),
            .func_name =
                loom_low_diagnostic_symbol_name(request->module, function_ref),
            .func_ref = function_ref,
            .target_facts = program->kernels[i].target_facts,
        };
      }
      loom_target_artifact_manifest_collect_options_t options;
      loom_target_artifact_manifest_collect_options_initialize(&options);
      options.mode = request->artifact_manifest.mode;
      options.artifact_name = request->identifier;
      options.artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_METALLIB;
      options.flags =
          LOOM_TARGET_ARTIFACT_MANIFEST_COLLECT_FLAG_ARTIFACT_BYTE_LENGTH;
      options.artifact_byte_length =
          iree_byte_sequence_length(artifact->contents);
      const loom_target_entry_list_t entry_list = {
          .values = entries,
          .count = (uint16_t)program->kernel_count,
      };
      status = loom_target_artifact_manifest_collect_json_from_entries(
          request->module, entry_list, &options, request->scratch_arena,
          request->allocator, &manifest_json);
    }
    if (iree_status_is_ok(status)) {
      iree_byte_span_t contents =
          iree_make_byte_span((uint8_t*)manifest_json.contents.data,
                              manifest_json.contents.data_length);
      status = iree_byte_sequence_create_from_span_move(
          &contents, request->allocator, &manifest_contents);
      if (iree_status_is_ok(status)) {
        manifest_json.contents = iree_const_byte_span_empty();
      }
    }
  }
  if (iree_status_is_ok(status)) {
    const loom_target_emit_sidecar_artifact_t manifest = {
        .kind = LOOM_TARGET_EMIT_SIDECAR_ARTIFACT_KIND_ARTIFACT_MANIFEST,
        .identifier = request->artifact_manifest.identifier,
        .contents = manifest_contents,
    };
    status = loom_target_emit_artifact_retain_metadata(
        retain_target_bundle ? program->target_bundle : NULL,
        emit_artifact_manifest ? 1 : 0, &manifest, request->allocator,
        artifact);
  }
  iree_byte_sequence_release(manifest_contents);
  loom_target_artifact_manifest_json_release(&manifest_json,
                                             request->allocator);
  return status;
}

static iree_status_t loom_metal_metallib_emit_for_platform(
    const loom_target_emit_request_t* request,
    loom_metal_metallib_platform_t platform, const char* triple,
    bool* out_emitted, loom_target_emit_artifact_t* out_artifact) {
  *out_emitted = false;
  *out_artifact = (loom_target_emit_artifact_t){0};

  loom_metal_air_module_t air_module;
  loom_metal_air_module_initialize(request->scratch_arena->block_pool,
                                   &air_module);
  air_module.triple = iree_make_cstring_view(triple);
  iree_string_builder_t metadata;
  iree_string_builder_initialize(request->allocator, &metadata);
  loom_metal_metallib_program_t program = {0};
  bool accepted = false;
  iree_status_t status = iree_string_builder_append_cstring(
      &metadata, "// loom.metal.v1 language=4.0 math=safe\n");
  if (iree_status_is_ok(status)) {
    status = loom_metal_air_module_add_air_metadata(&air_module, NULL);
  }
  if (iree_status_is_ok(status)) {
    status = loom_metal_metallib_emit_kernels(request, &air_module, &metadata,
                                              &program, &accepted);
  }
  loom_target_emit_artifact_t artifact = {0};
  if (iree_status_is_ok(status) && accepted) {
    status = loom_metal_metallib_build_executable(
        request, platform, &air_module, &program,
        iree_string_builder_view(&metadata), &artifact.contents);
  }
  if (iree_status_is_ok(status) && accepted) {
    artifact.target_artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_METALLIB;
    status = loom_metal_metallib_attach_artifact_metadata(request, &program,
                                                          &artifact);
  }
  if (iree_status_is_ok(status) && accepted) {
    *out_artifact = artifact;
    artifact = (loom_target_emit_artifact_t){0};
    *out_emitted = true;
  }
  loom_target_emit_artifact_release(&artifact);
  iree_string_builder_deinitialize(&metadata);
  loom_metal_air_module_deinitialize(&air_module);
  return status;
}

static iree_status_t loom_metal_metallib_emit(
    const loom_target_emit_request_t* request, bool* out_emitted,
    loom_target_emit_artifact_t* out_artifact) {
  return loom_metal_metallib_emit_for_platform(
      request, LOOM_METAL_METALLIB_PLATFORM_MACOS,
      LOOM_METAL_AIR_TRIPLE_MACOS26, out_emitted, out_artifact);
}

static iree_status_t loom_metal_metallib_emit_visionos(
    const loom_target_emit_request_t* request, bool* out_emitted,
    loom_target_emit_artifact_t* out_artifact) {
  return loom_metal_metallib_emit_for_platform(
      request, LOOM_METAL_METALLIB_PLATFORM_VISIONOS,
      LOOM_METAL_AIR_TRIPLE_VISIONOS26, out_emitted, out_artifact);
}

static iree_status_t loom_metal_metallib_emit_visionos_simulator(
    const loom_target_emit_request_t* request, bool* out_emitted,
    loom_target_emit_artifact_t* out_artifact) {
  return loom_metal_metallib_emit_for_platform(
      request, LOOM_METAL_METALLIB_PLATFORM_VISIONOS_SIMULATOR,
      LOOM_METAL_AIR_TRIPLE_VISIONOS26_SIMULATOR, out_emitted, out_artifact);
}

const loom_target_emitter_t loom_metal_metallib_emitter = {
    .name = IREE_SVL("metallib"),
    .public_artifact_format = IREE_SVL("metallib"),
    .default_identifier = IREE_SVL("module.metallib"),
    .target_artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_METALLIB,
    .default_pipeline_options =
        {
            .control_flow_lowering = LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG,
        },
    .emit = loom_metal_metallib_emit,
};

static const loom_target_emitter_t loom_metal_metallib_visionos_emitter = {
    .name = IREE_SVL("metallib-visionos"),
    .public_artifact_format = IREE_SVL("metallib-visionos"),
    .default_identifier = IREE_SVL("module.metallib"),
    .target_artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_METALLIB,
    .default_pipeline_options =
        {
            .control_flow_lowering = LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG,
        },
    .emit = loom_metal_metallib_emit_visionos,
};

static const loom_target_emitter_t
    loom_metal_metallib_visionos_simulator_emitter = {
        .name = IREE_SVL("metallib-visionos-simulator"),
        .public_artifact_format = IREE_SVL("metallib-visionos-simulator"),
        .default_identifier = IREE_SVL("module.metallib"),
        .target_artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_METALLIB,
        .default_pipeline_options =
            {
                .control_flow_lowering = LOOM_TARGET_CONTROL_FLOW_LOWERING_CFG,
            },
        .emit = loom_metal_metallib_emit_visionos_simulator,
};

const loom_target_provider_t loom_metal_metallib_provider = {
    .emitter_list =
        {
            .values =
                (const loom_target_emitter_t* const[]){
                    &loom_metal_metallib_emitter,
                    &loom_metal_metallib_visionos_emitter,
                    &loom_metal_metallib_visionos_simulator_emitter},
            .count = 3,
        },
    .canonical_kernel_emitter = &loom_metal_metallib_emitter,
    .canonical_kernel_fact_type = &loom_metal_target_fact_type,
};

static const loom_target_provider_t* const kMetalCompilerProviders[] = {
    &loom_metal_target_provider,
    &loom_metal_metallib_provider,
};

const loom_target_provider_set_t loom_metal_compiler_provider_set = {
    .providers = kMetalCompilerProviders,
    .provider_count = IREE_ARRAYSIZE(kMetalCompilerProviders),
};
