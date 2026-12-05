// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/executable_format.h"

#include <inttypes.h>
#include <string.h>

#define IREE_HAL_METAL_HEADER_PREFIX "loom.metal.v1"
#define IREE_HAL_METAL_BDA_PREFIX "iree.metal.bda.v1"
#define IREE_HAL_METAL_BDA_PARAMETERS_PREFIX "iree.metal.bda.parameters.v1"

//===----------------------------------------------------------------------===//
// Metadata line iteration
//===----------------------------------------------------------------------===//

typedef struct iree_hal_metal_metadata_cursor_t {
  // Remaining unread source text.
  iree_string_view_t remaining;
} iree_hal_metal_metadata_cursor_t;

static bool iree_hal_metal_is_line_space(char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\v' || c == '\f';
}

static iree_string_view_t iree_hal_metal_trim_line(iree_string_view_t value) {
  while (value.size && iree_hal_metal_is_line_space(value.data[0])) {
    value = iree_string_view_remove_prefix(value, 1);
  }
  while (value.size &&
         iree_hal_metal_is_line_space(value.data[value.size - 1])) {
    value = iree_string_view_remove_suffix(value, 1);
  }
  return value;
}

// Returns the next comment body in the leading comment block. Blank lines are
// skipped; the first other line ends the block.
static bool iree_hal_metal_metadata_cursor_next(
    iree_hal_metal_metadata_cursor_t* cursor, iree_string_view_t* out_body) {
  while (cursor->remaining.size) {
    iree_string_view_t line = iree_string_view_empty();
    iree_string_view_t tail = iree_string_view_empty();
    if (iree_string_view_split(cursor->remaining, '\n', &line, &tail) < 0) {
      line = cursor->remaining;
      tail = iree_string_view_empty();
    }
    line = iree_hal_metal_trim_line(line);
    if (iree_string_view_is_empty(line)) {
      cursor->remaining = tail;
      continue;
    }
    if (!iree_string_view_consume_prefix(&line, IREE_SV("//"))) {
      cursor->remaining = iree_string_view_empty();
      return false;
    }
    cursor->remaining = tail;
    *out_body = iree_hal_metal_trim_line(line);
    return true;
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Scalar field parsing
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_metal_parse_metadata_uint64(
    iree_string_view_t value, uint64_t max_value, const char* field_name,
    uint64_t* out_value) {
  if (iree_string_view_is_empty(value)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal BDA metadata field '%s' is empty",
                            field_name);
  }
  uint64_t parsed_value = 0;
  for (iree_host_size_t i = 0; i < value.size; ++i) {
    const char c = value.data[i];
    if (c < '0' || c > '9') {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA metadata field '%s' has non-decimal value '%.*s'",
          field_name, (int)value.size, value.data);
    }
    const uint64_t digit = (uint64_t)(c - '0');
    if (parsed_value > (max_value - digit) / 10u) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "Metal BDA metadata field '%s' value '%.*s' overflows", field_name,
          (int)value.size, value.data);
    }
    parsed_value = parsed_value * 10u + digit;
  }
  *out_value = parsed_value;
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_parse_metadata_uint32(
    iree_string_view_t value, uint32_t max_value, const char* field_name,
    uint32_t* out_value) {
  uint64_t parsed_value = 0;
  IREE_RETURN_IF_ERROR(iree_hal_metal_parse_metadata_uint64(
      value, max_value, field_name, &parsed_value));
  *out_value = (uint32_t)parsed_value;
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_parse_metadata_pair_u32_u32(
    iree_string_view_t value, const char* field_name, uint32_t* out_lhs,
    uint32_t* out_rhs) {
  iree_string_view_t lhs = iree_string_view_empty();
  iree_string_view_t rhs = iree_string_view_empty();
  if (iree_string_view_split(value, ',', &lhs, &rhs) < 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Metal BDA metadata field '%s' must be '<uint32>,<uint32>'",
        field_name);
  }
  IREE_RETURN_IF_ERROR(iree_hal_metal_parse_metadata_uint32(
      lhs, UINT32_MAX, field_name, out_lhs));
  return iree_hal_metal_parse_metadata_uint32(rhs, UINT32_MAX, field_name,
                                              out_rhs);
}

static iree_status_t iree_hal_metal_parse_metadata_pair_u32_u64(
    iree_string_view_t value, const char* field_name, uint32_t* out_lhs,
    uint64_t* out_rhs) {
  iree_string_view_t lhs = iree_string_view_empty();
  iree_string_view_t rhs = iree_string_view_empty();
  if (iree_string_view_split(value, ',', &lhs, &rhs) < 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Metal BDA metadata field '%s' must be '<uint32>,<uint64>'",
        field_name);
  }
  IREE_RETURN_IF_ERROR(iree_hal_metal_parse_metadata_uint32(
      lhs, UINT32_MAX, field_name, out_lhs));
  return iree_hal_metal_parse_metadata_uint64(rhs, UINT64_MAX, field_name,
                                              out_rhs);
}

static iree_status_t iree_hal_metal_parse_metadata_triple_u32(
    iree_string_view_t value, const char* field_name, uint32_t out_values[3]) {
  iree_string_view_t x = iree_string_view_empty();
  iree_string_view_t yz = iree_string_view_empty();
  iree_string_view_t y = iree_string_view_empty();
  iree_string_view_t z = iree_string_view_empty();
  if (iree_string_view_split(value, ',', &x, &yz) < 0 ||
      iree_string_view_split(yz, ',', &y, &z) < 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Metal BDA metadata field '%s' must be '<uint32>,<uint32>,<uint32>'",
        field_name);
  }
  IREE_RETURN_IF_ERROR(iree_hal_metal_parse_metadata_uint32(
      x, UINT32_MAX, field_name, &out_values[0]));
  IREE_RETURN_IF_ERROR(iree_hal_metal_parse_metadata_uint32(
      y, UINT32_MAX, field_name, &out_values[1]));
  return iree_hal_metal_parse_metadata_uint32(z, UINT32_MAX, field_name,
                                              &out_values[2]);
}

//===----------------------------------------------------------------------===//
// Header line
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_metal_parse_header_line(
    iree_string_view_t tokens, iree_hal_metal_executable_info_t* info) {
  while (!iree_string_view_is_empty(tokens)) {
    iree_host_size_t token_end = 0;
    while (token_end < tokens.size &&
           !iree_hal_metal_is_line_space(tokens.data[token_end])) {
      ++token_end;
    }
    iree_string_view_t token = iree_string_view_substr(tokens, 0, token_end);
    tokens = iree_hal_metal_trim_line(
        iree_string_view_remove_prefix(tokens, token_end));
    iree_string_view_t key = iree_string_view_empty();
    iree_string_view_t value = iree_string_view_empty();
    if (iree_string_view_split(token, '=', &key, &value) < 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal executable header token '%.*s' must be '<key>=<value>'",
          (int)token.size, token.data);
    }
    if (iree_string_view_equal(key, IREE_SV("language"))) {
      if (iree_string_view_equal(value, IREE_SV("3.2"))) {
        info->language_version = IREE_HAL_METAL_LANGUAGE_VERSION_3_2;
      } else if (iree_string_view_equal(value, IREE_SV("4.0"))) {
        info->language_version = IREE_HAL_METAL_LANGUAGE_VERSION_4_0;
      } else {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "Metal executable language '%.*s' is not one of 3.2 or 4.0",
            (int)value.size, value.data);
      }
    } else if (iree_string_view_equal(key, IREE_SV("math"))) {
      if (iree_string_view_equal(value, IREE_SV("relaxed"))) {
        info->math_mode = IREE_HAL_METAL_MATH_MODE_RELAXED;
      } else if (iree_string_view_equal(value, IREE_SV("safe"))) {
        info->math_mode = IREE_HAL_METAL_MATH_MODE_SAFE;
      } else if (iree_string_view_equal(value, IREE_SV("fast"))) {
        info->math_mode = IREE_HAL_METAL_MATH_MODE_FAST;
      } else {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "Metal executable math mode '%.*s' is not one of safe, relaxed, "
            "or fast",
            (int)value.size, value.data);
      }
    }
    // Unknown keys are reserved for producers newer than this runtime.
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Export records
//===----------------------------------------------------------------------===//

typedef struct iree_hal_metal_export_parse_state_t {
  // Metadata receiving parsed fields.
  iree_hal_metal_export_metadata_t* metadata;
  bool has_workgroup_size;
  bool has_root_layout;
  bool has_constant_offset;
  bool has_constant_byte_length;
  bool has_workgroup_storage_pool;
  bool has_binding_count;
  bool has_binding_requirements;
} iree_hal_metal_export_parse_state_t;

typedef struct iree_hal_metal_parse_state_t {
  iree_hal_metal_executable_info_t* info;
  iree_hal_metal_export_parse_state_t* exports;
  // Whether the current pass populates per-binding requirement arrays.
  bool populate_binding_requirements;
  iree_allocator_t host_allocator;
} iree_hal_metal_parse_state_t;

// Splits `[name]<suffix>` after a record prefix. Returns an empty name when
// |value| does not begin with '['.
static iree_status_t iree_hal_metal_split_record_name(
    iree_string_view_t value, const char* record_kind,
    iree_string_view_t* out_name, iree_string_view_t* out_suffix) {
  *out_name = iree_string_view_empty();
  *out_suffix = iree_string_view_empty();
  if (iree_string_view_is_empty(value) ||
      iree_string_view_starts_with(value, IREE_SV(".")) ||
      iree_string_view_starts_with(value, IREE_SV("="))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal %s metadata requires an entry name",
                            record_kind);
  }
  if (!iree_string_view_consume_prefix(&value, IREE_SV("["))) {
    return iree_ok_status();  // A different metadata version.
  }
  const iree_host_size_t name_end =
      iree_string_view_find_last_of(value, IREE_SV("]"), IREE_STRING_VIEW_NPOS);
  if (name_end == IREE_STRING_VIEW_NPOS || name_end == 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Metal %s metadata requires a nonempty [entry] name", record_kind);
  }
  *out_name = iree_string_view_substr(value, 0, name_end);
  *out_suffix = iree_string_view_remove_prefix(value, name_end + 1);
  return iree_ok_status();
}

static iree_hal_metal_export_parse_state_t* iree_hal_metal_lookup_export(
    iree_hal_metal_parse_state_t* state, iree_string_view_t name) {
  for (iree_host_size_t i = 0; i < state->info->export_count; ++i) {
    if (iree_string_view_equal(state->info->exports[i].name, name)) {
      return &state->exports[i];
    }
  }
  return NULL;
}

static iree_status_t iree_hal_metal_parse_bda_parameters(
    iree_string_view_t value, iree_hal_metal_parse_state_t* state,
    iree_hal_metal_export_metadata_t* metadata) {
  metadata->has_parameters = true;
  if (iree_string_view_is_empty(value)) {
    return iree_ok_status();
  }

  iree_host_size_t parameter_count = 0;
  iree_string_view_t remaining = value;
  while (!iree_string_view_is_empty(remaining)) {
    iree_string_view_t token = iree_string_view_empty();
    iree_string_view_t tail = iree_string_view_empty();
    const intptr_t separator =
        iree_string_view_split(remaining, ';', &token, &tail);
    if (iree_string_view_is_empty(token) ||
        (separator >= 0 && iree_string_view_is_empty(tail))) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA parameter metadata contains an empty parameter token");
    }
    ++parameter_count;
    if (parameter_count > UINT16_MAX) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "Metal BDA parameter metadata exceeds %u logical parameters",
          UINT16_MAX);
    }
    remaining = tail;
  }

  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      state->host_allocator, parameter_count, sizeof(metadata->parameters[0]),
      (void**)&metadata->parameters));
  metadata->parameter_count = (uint16_t)parameter_count;

  remaining = value;
  for (iree_host_size_t i = 0; i < parameter_count; ++i) {
    iree_string_view_t token = iree_string_view_empty();
    iree_string_view_t tail = iree_string_view_empty();
    iree_string_view_split(remaining, ';', &token, &tail);
    iree_hal_metal_bda_parameter_t* parameter = &metadata->parameters[i];
    *parameter = (iree_hal_metal_bda_parameter_t){0};
    if (iree_string_view_consume_prefix(&token, IREE_SV("b"))) {
      uint32_t binding_ordinal = 0;
      IREE_RETURN_IF_ERROR(iree_hal_metal_parse_metadata_uint32(
          token, UINT16_MAX, "parameter binding ordinal", &binding_ordinal));
      parameter->type = IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BINDING;
      parameter->offset = (uint16_t)binding_ordinal;
    } else if (iree_string_view_consume_prefix(&token, IREE_SV("c"))) {
      uint32_t constant_offset = 0;
      uint32_t constant_size = 0;
      IREE_RETURN_IF_ERROR(iree_hal_metal_parse_metadata_pair_u32_u32(
          token, "constant parameter", &constant_offset, &constant_size));
      if (constant_offset > UINT16_MAX || constant_size > UINT16_MAX) {
        return iree_make_status(
            IREE_STATUS_OUT_OF_RANGE,
            "Metal BDA constant parameter offset or size exceeds %u",
            UINT16_MAX);
      }
      if (constant_size != sizeof(uint8_t) &&
          constant_size != sizeof(uint16_t) &&
          constant_size != sizeof(uint32_t) &&
          constant_size != sizeof(uint64_t)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "Metal BDA constant parameter size %u is not a supported scalar "
            "byte length",
            constant_size);
      }
      parameter->type = IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_CONSTANT;
      parameter->offset = (uint16_t)constant_offset;
      parameter->size = (uint8_t)constant_size;
    } else {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA parameter metadata token '%.*s' has unknown type",
          (int)token.size, token.data);
    }
    remaining = tail;
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_parse_bda_field(
    iree_string_view_t value, iree_hal_metal_parse_state_t* state,
    iree_hal_metal_export_parse_state_t* export_state) {
  iree_hal_metal_export_metadata_t* metadata = export_state->metadata;
  if (iree_string_view_is_empty(value)) {
    return iree_ok_status();
  }
  if (!iree_string_view_consume_prefix(&value, IREE_SV("."))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal BDA metadata field must follow '.'");
  }
  if (state->populate_binding_requirements &&
      !iree_string_view_starts_with(value, IREE_SV("binding."))) {
    return iree_ok_status();
  }

  if (iree_string_view_consume_prefix(&value, IREE_SV("workgroup_size="))) {
    if (export_state->has_workgroup_size) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA metadata workgroup size is duplicated");
    }
    export_state->has_workgroup_size = true;
    IREE_RETURN_IF_ERROR(iree_hal_metal_parse_metadata_triple_u32(
        value, "workgroup_size", metadata->workgroup_size));
    if (metadata->workgroup_size[0] == 0 || metadata->workgroup_size[1] == 0 ||
        metadata->workgroup_size[2] == 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA metadata workgroup size dimensions must be nonzero");
    }
    return iree_ok_status();
  }

  if (iree_string_view_consume_prefix(&value, IREE_SV("subgroup_size="))) {
    if (metadata->subgroup_size != 0) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "Metal BDA metadata subgroup size is duplicated");
    }
    uint32_t subgroup_size = 0;
    IREE_RETURN_IF_ERROR(iree_hal_metal_parse_metadata_uint32(
        value, UINT32_MAX, "subgroup_size", &subgroup_size));
    if (subgroup_size == 0 ||
        !iree_device_size_is_power_of_two(subgroup_size)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA metadata subgroup size must be a nonzero power of two");
    }
    metadata->subgroup_size = subgroup_size;
    return iree_ok_status();
  }

  if (iree_string_view_consume_prefix(&value, IREE_SV("root="))) {
    if (export_state->has_root_layout) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "Metal BDA metadata root layout is duplicated");
    }
    export_state->has_root_layout = true;
    return iree_hal_metal_parse_metadata_pair_u32_u32(
        value, "root", &metadata->root_offset, &metadata->root_length);
  }

  if (iree_string_view_consume_prefix(&value, IREE_SV("constant_offset="))) {
    if (export_state->has_constant_offset) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA metadata constant offset is duplicated");
    }
    export_state->has_constant_offset = true;
    return iree_hal_metal_parse_metadata_uint32(
        value, UINT32_MAX, "constant_offset", &metadata->constant_offset);
  }

  if (iree_string_view_consume_prefix(&value, IREE_SV("constant_length="))) {
    if (export_state->has_constant_byte_length) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA metadata constant length is duplicated");
    }
    export_state->has_constant_byte_length = true;
    return iree_hal_metal_parse_metadata_uint32(
        value, UINT32_MAX, "constant_length", &metadata->constant_byte_length);
  }

  if (iree_string_view_consume_prefix(&value,
                                      IREE_SV("workgroup_storage_pool="))) {
    if (export_state->has_workgroup_storage_pool) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA metadata workgroup storage pool is duplicated");
    }
    export_state->has_workgroup_storage_pool = true;
    IREE_RETURN_IF_ERROR(iree_hal_metal_parse_metadata_pair_u32_u32(
        value, "workgroup_storage_pool", &metadata->workgroup_storage_offset,
        &metadata->workgroup_storage_byte_length));
    if (metadata->workgroup_storage_byte_length == 0 ||
        (metadata->workgroup_storage_offset % sizeof(uint64_t)) != 0 ||
        metadata->workgroup_storage_offset >
            UINT32_MAX -
                sizeof(iree_hal_metal_workgroup_storage_pool_descriptor_t)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA metadata workgroup storage pool needs a nonzero slot "
          "length and an 8-byte aligned descriptor offset");
    }
    return iree_ok_status();
  }

  if (iree_string_view_consume_prefix(&value, IREE_SV("bindings="))) {
    if (export_state->has_binding_count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "Metal BDA metadata binding count is duplicated");
    }
    export_state->has_binding_count = true;
    uint32_t binding_count = 0;
    IREE_RETURN_IF_ERROR(iree_hal_metal_parse_metadata_uint32(
        value, UINT16_MAX, "bindings", &binding_count));
    metadata->binding_count_known = true;
    metadata->binding_count = (uint16_t)binding_count;
    return iree_ok_status();
  }

  if (iree_string_view_consume_prefix(&value, IREE_SV("binding."))) {
    iree_string_view_t ordinal_text = iree_string_view_empty();
    iree_string_view_t requirement_text = iree_string_view_empty();
    if (iree_string_view_split(value, '=', &ordinal_text, &requirement_text) <
        0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA binding metadata must be "
          "'binding.<ordinal>=<alignment>,<minimum_length>'");
    }
    uint32_t binding_ordinal = 0;
    IREE_RETURN_IF_ERROR(iree_hal_metal_parse_metadata_uint32(
        ordinal_text, UINT16_MAX, "binding ordinal", &binding_ordinal));
    uint32_t minimum_alignment = 0;
    uint64_t minimum_length = 0;
    IREE_RETURN_IF_ERROR(iree_hal_metal_parse_metadata_pair_u32_u64(
        requirement_text, "binding requirement", &minimum_alignment,
        &minimum_length));
    if (minimum_alignment == 0 ||
        !iree_device_size_is_power_of_two(minimum_alignment)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA binding metadata for ordinal %u has invalid alignment %u",
          binding_ordinal, minimum_alignment);
    }
    export_state->has_binding_requirements = true;
    if (!metadata->binding_requirements) {
      return iree_ok_status();  // Counting pass.
    }
    if (binding_ordinal >= metadata->binding_count) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA binding metadata ordinal %u exceeds binding count %u",
          binding_ordinal, metadata->binding_count);
    }
    iree_hal_metal_bda_binding_requirement_t* requirement =
        &metadata->binding_requirements[binding_ordinal];
    if (requirement->minimum_alignment != 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA binding metadata for ordinal %u is duplicated",
          binding_ordinal);
    }
    *requirement = (iree_hal_metal_bda_binding_requirement_t){
        .minimum_alignment = minimum_alignment,
        .minimum_length = minimum_length,
    };
    return iree_ok_status();
  }

  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "Metal BDA metadata has unknown field '%.*s'",
                          (int)value.size, value.data);
}

// Parses one metadata comment body for the current pass.
static iree_status_t iree_hal_metal_parse_record(
    iree_string_view_t body, iree_hal_metal_parse_state_t* state) {
  const bool is_parameters = iree_string_view_consume_prefix(
      &body, IREE_SV(IREE_HAL_METAL_BDA_PARAMETERS_PREFIX));
  if (!is_parameters && !iree_string_view_consume_prefix(
                            &body, IREE_SV(IREE_HAL_METAL_BDA_PREFIX))) {
    return iree_ok_status();
  }
  const char* record_kind = is_parameters ? "BDA parameter v1" : "BDA v1";
  iree_string_view_t name = iree_string_view_empty();
  iree_string_view_t suffix = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(
      iree_hal_metal_split_record_name(body, record_kind, &name, &suffix));
  if (iree_string_view_is_empty(name)) {
    return iree_ok_status();
  }
  iree_hal_metal_export_parse_state_t* export_state =
      iree_hal_metal_lookup_export(state, name);
  if (!export_state) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "Metal export '%.*s' missing from first pass",
                            (int)name.size, name.data);
  }
  iree_status_t status = iree_ok_status();
  if (is_parameters) {
    if (state->populate_binding_requirements) {
      return iree_ok_status();
    }
    if (!iree_string_view_consume_prefix(&suffix, IREE_SV("="))) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA parameter metadata must follow '[entry]='");
    }
    if (export_state->metadata->has_parameters) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "Metal BDA parameter table is duplicated");
    }
    status = iree_hal_metal_parse_bda_parameters(suffix, state,
                                                 export_state->metadata);
  } else {
    status = iree_hal_metal_parse_bda_field(suffix, state, export_state);
  }
  return iree_status_annotate_f(status, "Metal export '%.*s'", (int)name.size,
                                name.data);
}

static iree_status_t iree_hal_metal_validate_export(
    const iree_hal_metal_export_parse_state_t* export_state) {
  const iree_hal_metal_export_metadata_t* metadata = export_state->metadata;
  if (!export_state->has_workgroup_size) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Metal BDA metadata requires a workgroup_size field");
  }
  if (metadata->root_offset != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal BDA metadata root offset must be zero");
  }
  if (metadata->root_length != IREE_HAL_METAL_BDA_ROOT_BYTE_LENGTH) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Metal BDA metadata root length %u does not match ABI v1 length %u",
        metadata->root_length, IREE_HAL_METAL_BDA_ROOT_BYTE_LENGTH);
  }
  if ((metadata->constant_offset % sizeof(uint32_t)) != 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Metal BDA metadata constant offset must be 4-byte aligned");
  }
  if ((metadata->constant_byte_length % sizeof(uint32_t)) != 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Metal BDA metadata constant byte length must be 4-byte aligned");
  }
  const uint64_t constant_end =
      (uint64_t)metadata->constant_offset + metadata->constant_byte_length;
  if (constant_end > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "Metal BDA metadata constant range overflows");
  }
  const uint64_t root_end =
      (uint64_t)metadata->root_offset + metadata->root_length;
  if (metadata->constant_byte_length != 0 &&
      metadata->root_offset < constant_end &&
      metadata->constant_offset < root_end) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Metal BDA metadata inline constants overlap the hidden root");
  }
  if (metadata->workgroup_storage_byte_length != 0) {
    const uint64_t address_begin = metadata->workgroup_storage_offset;
    const uint64_t address_end =
        address_begin +
        sizeof(iree_hal_metal_workgroup_storage_pool_descriptor_t);
    if ((metadata->root_offset < address_end && address_begin < root_end) ||
        (metadata->constant_byte_length != 0 &&
         metadata->constant_offset < address_end &&
         address_begin < constant_end)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA metadata workgroup storage address overlaps the hidden "
          "root or inline constants");
    }
  }
  if (export_state->has_binding_requirements &&
      !export_state->has_binding_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Metal BDA binding requirements require an explicit binding count");
  }
  if (export_state->has_binding_requirements && metadata->binding_count == 0) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "Metal BDA binding requirements require a non-zero binding count");
  }
  if (metadata->has_parameters) {
    if (!export_state->has_binding_count ||
        !export_state->has_constant_byte_length) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA parameter metadata requires explicit bindings and "
          "constant_length fields");
    }
    uint16_t expected_binding_ordinal = 0;
    uint32_t expected_constant_offset = 0;
    for (uint16_t i = 0; i < metadata->parameter_count; ++i) {
      const iree_hal_metal_bda_parameter_t* parameter =
          &metadata->parameters[i];
      if (parameter->type ==
          IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BINDING) {
        if (parameter->offset != expected_binding_ordinal) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "Metal BDA parameter %u maps binding %u but expected dense "
              "binding %u",
              i, parameter->offset, expected_binding_ordinal);
        }
        ++expected_binding_ordinal;
      } else {
        if (parameter->offset != expected_constant_offset) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "Metal BDA parameter %u maps constant byte offset %u but "
              "expected packed offset %u",
              i, parameter->offset, expected_constant_offset);
        }
        expected_constant_offset +=
            iree_max((uint16_t)sizeof(uint32_t), parameter->size);
        const uint64_t native_offset =
            (uint64_t)metadata->constant_offset + parameter->offset;
        if (native_offset > UINT16_MAX) {
          return iree_make_status(
              IREE_STATUS_OUT_OF_RANGE,
              "Metal BDA parameter %u native offset %" PRIu64 " exceeds %u", i,
              native_offset, UINT16_MAX);
        }
      }
    }
    if (expected_binding_ordinal != metadata->binding_count) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA parameter table covers %u bindings but metadata declares "
          "%u",
          expected_binding_ordinal, metadata->binding_count);
    }
    if (expected_constant_offset != metadata->constant_byte_length) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "Metal BDA parameter table covers %u constant bytes but metadata "
          "declares %u",
          expected_constant_offset, metadata->constant_byte_length);
    }
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_scan_records(
    iree_string_view_t source, iree_hal_metal_parse_state_t* state) {
  iree_hal_metal_metadata_cursor_t cursor = {.remaining = source};
  iree_string_view_t body = iree_string_view_empty();
  while (iree_hal_metal_metadata_cursor_next(&cursor, &body)) {
    IREE_RETURN_IF_ERROR(iree_hal_metal_parse_record(body, state));
  }
  return iree_ok_status();
}

// Collects the header options and the unique export names in first-appearance
// order. |out_names| has capacity for every metadata line.
static iree_status_t iree_hal_metal_collect_exports(
    iree_string_view_t source, iree_hal_metal_executable_info_t* info,
    iree_host_size_t name_capacity, iree_string_view_t* names,
    iree_host_size_t* out_name_count) {
  *out_name_count = 0;
  bool has_header = false;
  iree_hal_metal_metadata_cursor_t cursor = {.remaining = source};
  iree_string_view_t body = iree_string_view_empty();
  while (iree_hal_metal_metadata_cursor_next(&cursor, &body)) {
    iree_string_view_t header_tokens = body;
    if (iree_string_view_consume_prefix(
            &header_tokens, IREE_SV(IREE_HAL_METAL_HEADER_PREFIX)) &&
        (iree_string_view_is_empty(header_tokens) ||
         iree_hal_metal_is_line_space(header_tokens.data[0]))) {
      if (has_header) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "Metal executable header is duplicated");
      }
      has_header = true;
      IREE_RETURN_IF_ERROR(iree_hal_metal_parse_header_line(
          iree_hal_metal_trim_line(header_tokens), info));
      continue;
    }
    const bool is_parameters = iree_string_view_consume_prefix(
        &body, IREE_SV(IREE_HAL_METAL_BDA_PARAMETERS_PREFIX));
    if (!is_parameters && !iree_string_view_consume_prefix(
                              &body, IREE_SV(IREE_HAL_METAL_BDA_PREFIX))) {
      continue;
    }
    iree_string_view_t name = iree_string_view_empty();
    iree_string_view_t suffix = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(iree_hal_metal_split_record_name(
        body, is_parameters ? "BDA parameter v1" : "BDA v1", &name, &suffix));
    if (iree_string_view_is_empty(name)) {
      continue;
    }
    bool found = false;
    for (iree_host_size_t i = 0; i < *out_name_count && !found; ++i) {
      found = iree_string_view_equal(names[i], name);
    }
    if (!found) {
      if (*out_name_count >= name_capacity) {
        return iree_make_status(IREE_STATUS_INTERNAL,
                                "Metal export name capacity exceeded");
      }
      names[(*out_name_count)++] = name;
    }
  }
  return iree_ok_status();
}

void iree_hal_metal_executable_info_deinitialize(
    iree_hal_metal_executable_info_t* info, iree_allocator_t host_allocator) {
  if (!info) {
    return;
  }
  for (iree_host_size_t i = 0; i < info->export_count; ++i) {
    iree_allocator_free(host_allocator, info->exports[i].binding_requirements);
    iree_allocator_free(host_allocator, info->exports[i].parameters);
  }
  iree_allocator_free(host_allocator, info->exports);
  memset(info, 0, sizeof(*info));
}

iree_status_t iree_hal_metal_executable_info_parse(
    iree_const_byte_span_t executable_data, iree_allocator_t host_allocator,
    iree_hal_metal_executable_info_t* out_info) {
  IREE_ASSERT_ARGUMENT(out_info);
  memset(out_info, 0, sizeof(*out_info));
  out_info->language_version = IREE_HAL_METAL_LANGUAGE_VERSION_3_2;
  out_info->math_mode = IREE_HAL_METAL_MATH_MODE_RELAXED;

  iree_string_view_t source = iree_make_string_view(
      (const char*)executable_data.data, executable_data.data_length);
  // A metallib executable carries the container after the metadata text and a
  // NUL separator; the text then holds only metadata records.
  const char* separator = memchr(source.data, 0, source.size);
  if (separator) {
    iree_host_size_t library_offset = (iree_host_size_t)(separator - source.data);
    while (library_offset < source.size && source.data[library_offset] == 0) {
      ++library_offset;
    }
    const iree_host_size_t library_length = source.size - library_offset;
    if (library_length >= 4 &&
        memcmp(source.data + library_offset, "MTLB", 4) == 0) {
      out_info->library = iree_make_const_byte_span(
          executable_data.data + library_offset, library_length);
      source = iree_string_view_substr(
          source, 0, (iree_host_size_t)(separator - source.data));
    }
  }
  while (source.size && source.data[source.size - 1] == 0) {
    source = iree_string_view_remove_suffix(source, 1);
  }
  if (iree_string_view_is_empty(source)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal executable source is empty");
  }
  if (memchr(source.data, 0, source.size)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal executable source contains NUL bytes; "
                            "expected UTF-8 MSL text");
  }
  out_info->source = source;

  // Bound the export count by the number of metadata lines.
  iree_host_size_t line_count = 0;
  {
    iree_hal_metal_metadata_cursor_t cursor = {.remaining = source};
    iree_string_view_t body = iree_string_view_empty();
    while (iree_hal_metal_metadata_cursor_next(&cursor, &body)) {
      ++line_count;
    }
  }
  iree_string_view_t* names = NULL;
  iree_hal_metal_export_parse_state_t* export_states = NULL;
  iree_host_size_t export_count = 0;
  iree_status_t status = iree_ok_status();
  if (line_count) {
    status = iree_allocator_malloc_array(host_allocator, line_count,
                                         sizeof(names[0]), (void**)&names);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_metal_collect_exports(source, out_info, line_count, names,
                                            &export_count);
  }
  if (iree_status_is_ok(status) && export_count == 0) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "Metal executable declares no exports; expected "
                              "'// " IREE_HAL_METAL_BDA_PREFIX
                              "[<name>].workgroup_size=x,y,z' records "
                              "before the first source line");
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(host_allocator, export_count,
                                         sizeof(out_info->exports[0]),
                                         (void**)&out_info->exports);
  }
  if (iree_status_is_ok(status)) {
    memset(out_info->exports, 0, export_count * sizeof(out_info->exports[0]));
    out_info->export_count = export_count;
    status = iree_allocator_malloc_array(host_allocator, export_count,
                                         sizeof(export_states[0]),
                                         (void**)&export_states);
  }
  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < export_count; ++i) {
      iree_hal_metal_export_metadata_t* metadata = &out_info->exports[i];
      metadata->name = names[i];
      metadata->root_offset = 0;
      metadata->root_length = IREE_HAL_METAL_BDA_ROOT_BYTE_LENGTH;
      metadata->constant_offset = IREE_HAL_METAL_BDA_ROOT_BYTE_LENGTH;
      export_states[i] = (iree_hal_metal_export_parse_state_t){
          .metadata = metadata,
      };
    }
  }

  iree_hal_metal_parse_state_t state = {
      .info = out_info,
      .exports = export_states,
      .populate_binding_requirements = false,
      .host_allocator = host_allocator,
  };
  if (iree_status_is_ok(status)) {
    status = iree_hal_metal_scan_records(source, &state);
  }
  bool has_binding_requirements = false;
  for (iree_host_size_t i = 0; iree_status_is_ok(status) && i < export_count;
       ++i) {
    status = iree_status_annotate_f(
        iree_hal_metal_validate_export(&export_states[i]),
        "Metal export '%.*s'", (int)out_info->exports[i].name.size,
        out_info->exports[i].name.data);
    if (iree_status_is_ok(status) &&
        export_states[i].has_binding_requirements) {
      iree_hal_metal_export_metadata_t* metadata = &out_info->exports[i];
      metadata->binding_requirement_count = metadata->binding_count;
      status = iree_allocator_malloc_array(
          host_allocator, metadata->binding_requirement_count,
          sizeof(metadata->binding_requirements[0]),
          (void**)&metadata->binding_requirements);
      if (iree_status_is_ok(status)) {
        memset(metadata->binding_requirements, 0,
               metadata->binding_requirement_count *
                   sizeof(metadata->binding_requirements[0]));
      }
      has_binding_requirements = true;
    }
  }
  // Binding ordinals may precede their entry's count declaration; requirement
  // arrays are populated in a second pass once every count is known.
  if (iree_status_is_ok(status) && has_binding_requirements) {
    state.populate_binding_requirements = true;
    status = iree_hal_metal_scan_records(source, &state);
  }
  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < export_count; ++i) {
      iree_hal_metal_export_metadata_t* metadata = &out_info->exports[i];
      for (iree_host_size_t j = 0; j < metadata->binding_requirement_count;
           ++j) {
        if (metadata->binding_requirements[j].minimum_alignment == 0) {
          metadata->binding_requirements[j].minimum_alignment = 1;
        }
      }
    }
  }

  iree_allocator_free(host_allocator, export_states);
  iree_allocator_free(host_allocator, names);
  if (!iree_status_is_ok(status)) {
    iree_hal_metal_executable_info_deinitialize(out_info, host_allocator);
  }
  return status;
}

iree_hal_metal_workgroup_storage_pool_layout_t
iree_hal_metal_workgroup_storage_pool_layout(
    const iree_hal_metal_export_metadata_t* metadata,
    uint32_t resident_thread_capacity) {
  const uint64_t threads = (uint64_t)metadata->workgroup_size[0] *
                           metadata->workgroup_size[1] *
                           metadata->workgroup_size[2];
  const uint64_t slot_count =
      iree_max(1, (resident_thread_capacity + threads - 1) / threads);
  iree_hal_metal_workgroup_storage_pool_layout_t layout = {
      .slot_count = (uint32_t)slot_count,
      .occupancy_offset = slot_count * metadata->workgroup_storage_byte_length,
  };
  layout.byte_length = layout.occupancy_offset + slot_count * sizeof(uint32_t);
  return layout;
}
