// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/metal/metallib.h"

#include <string.h>

#include "loom/util/digest.h"

// Container layout (all fields little-endian):
//   header (0x58 bytes)
//   function list: u32 count, entries, header-extension tag list
//   public metadata: one tag list per function
//   private metadata: one tag list per function
//   module list: module bytes back to back
// A tag is a four-character code, a u16 payload length, and the payload. Tag
// lists end with the bare ENDT code. Each function entry and metadata list is
// prefixed by its u32 byte size including the size field.

#define LOOM_METAL_METALLIB_TAG_HEADER_SIZE 6u
#define LOOM_METAL_METALLIB_END_TAG_SIZE 4u
#define LOOM_METAL_METALLIB_SHA256_SIZE 32u
// Empty per-function metadata list: u32 size (8) followed by ENDT.
#define LOOM_METAL_METALLIB_EMPTY_METADATA_SIZE 8u
// Header word flags.
#define LOOM_METAL_METALLIB_FILE_FLAG_MACOS 0x8000u
#define LOOM_METAL_METALLIB_PLATFORM_FLAG_64BIT 0x80u
#define LOOM_METAL_METALLIB_FILE_TYPE_EXECUTABLE 0u

typedef struct loom_metal_metallib_cursor_t {
  // Next byte to write.
  uint8_t* position;
} loom_metal_metallib_cursor_t;

static void loom_metal_metallib_put_bytes(loom_metal_metallib_cursor_t* cursor,
                                          const void* data,
                                          iree_host_size_t length) {
  if (length != 0) {
    memcpy(cursor->position, data, length);
  }
  cursor->position += length;
}

static void loom_metal_metallib_put_u8(loom_metal_metallib_cursor_t* cursor,
                                       uint8_t value) {
  *cursor->position++ = value;
}

static void loom_metal_metallib_put_u16(loom_metal_metallib_cursor_t* cursor,
                                        uint16_t value) {
  loom_metal_metallib_put_u8(cursor, (uint8_t)value);
  loom_metal_metallib_put_u8(cursor, (uint8_t)(value >> 8));
}

static void loom_metal_metallib_put_u32(loom_metal_metallib_cursor_t* cursor,
                                        uint32_t value) {
  loom_metal_metallib_put_u16(cursor, (uint16_t)value);
  loom_metal_metallib_put_u16(cursor, (uint16_t)(value >> 16));
}

static void loom_metal_metallib_put_u64(loom_metal_metallib_cursor_t* cursor,
                                        uint64_t value) {
  loom_metal_metallib_put_u32(cursor, (uint32_t)value);
  loom_metal_metallib_put_u32(cursor, (uint32_t)(value >> 32));
}

static void loom_metal_metallib_put_tag(loom_metal_metallib_cursor_t* cursor,
                                        const char code[4],
                                        uint16_t payload_length) {
  loom_metal_metallib_put_bytes(cursor, code, 4);
  loom_metal_metallib_put_u16(cursor, payload_length);
}

static void loom_metal_metallib_put_end(loom_metal_metallib_cursor_t* cursor) {
  loom_metal_metallib_put_bytes(cursor, "ENDT", 4);
}

// Byte size of one function entry including its leading size field.
static iree_host_size_t loom_metal_metallib_entry_size(
    iree_string_view_t name) {
  return sizeof(uint32_t) +
         LOOM_METAL_METALLIB_TAG_HEADER_SIZE + name.size + 1 +   // NAME
         LOOM_METAL_METALLIB_TAG_HEADER_SIZE + 1 +               // TYPE
         LOOM_METAL_METALLIB_TAG_HEADER_SIZE +
         LOOM_METAL_METALLIB_SHA256_SIZE +                       // HASH
         LOOM_METAL_METALLIB_TAG_HEADER_SIZE + sizeof(uint64_t) +  // MDSZ
         LOOM_METAL_METALLIB_TAG_HEADER_SIZE + 3 * sizeof(uint64_t) +  // OFFT
         LOOM_METAL_METALLIB_TAG_HEADER_SIZE + 4 * sizeof(uint16_t) +  // VERS
         LOOM_METAL_METALLIB_END_TAG_SIZE;
}

iree_status_t loom_metal_metallib_build(
    loom_metal_metallib_versions_t versions,
    const iree_const_byte_span_t* modules, iree_host_size_t module_count,
    const loom_metal_metallib_function_t* functions,
    iree_host_size_t function_count, iree_allocator_t allocator,
    iree_byte_span_t* out_contents) {
  IREE_ASSERT_ARGUMENT(out_contents);
  *out_contents = iree_make_byte_span(NULL, 0);
  if (function_count == 0 || function_count > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "metallib requires 1..UINT32_MAX functions");
  }

  // Module offsets within the module list.
  uint64_t* module_offsets = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      allocator, module_count, sizeof(*module_offsets),
      (void**)&module_offsets));
  uint64_t module_list_size = 0;
  for (iree_host_size_t i = 0; i < module_count; ++i) {
    module_offsets[i] = module_list_size;
    module_list_size += modules[i].data_length;
  }

  iree_status_t status = iree_ok_status();
  iree_host_size_t entries_size = 0;
  for (iree_host_size_t i = 0; i < function_count && iree_status_is_ok(status);
       ++i) {
    const loom_metal_metallib_function_t* function = &functions[i];
    if (function->module_index >= module_count) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "metallib function %" PRIhsz
                                " names module %u of %" PRIhsz,
                                i, function->module_index, module_count);
    } else if (function->name.size == 0 ||
               function->name.size >= UINT16_MAX) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "metallib function name length %" PRIhsz
                                " is outside 1..65534",
                                function->name.size);
    } else {
      entries_size += loom_metal_metallib_entry_size(function->name);
    }
  }

  const iree_host_size_t function_list_size =
      sizeof(uint32_t) + entries_size + LOOM_METAL_METALLIB_END_TAG_SIZE;
  const iree_host_size_t metadata_size =
      function_count * LOOM_METAL_METALLIB_EMPTY_METADATA_SIZE;
  const uint64_t function_list_offset = LOOM_METAL_METALLIB_HEADER_SIZE;
  const uint64_t public_metadata_offset =
      function_list_offset + function_list_size;
  const uint64_t private_metadata_offset =
      public_metadata_offset + metadata_size;
  const uint64_t module_list_offset = private_metadata_offset + metadata_size;
  const uint64_t file_size = module_list_offset + module_list_size;
  if (iree_status_is_ok(status) && file_size > IREE_HOST_SIZE_MAX) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "metallib size exceeds host address space");
  }

  uint8_t* data = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(allocator, (iree_host_size_t)file_size,
                                   (void**)&data);
  }
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(allocator, module_offsets);
    return status;
  }

  loom_metal_metallib_cursor_t cursor = {.position = data};

  // Header.
  loom_metal_metallib_put_bytes(&cursor, LOOM_METAL_METALLIB_MAGIC, 4);
  const uint16_t file_flags =
      versions.platform == LOOM_METAL_METALLIB_PLATFORM_MACOS
          ? LOOM_METAL_METALLIB_FILE_FLAG_MACOS
          : 0;
  loom_metal_metallib_put_u16(&cursor,
                              (uint16_t)(file_flags | versions.file_major));
  loom_metal_metallib_put_u16(&cursor, versions.file_minor);
  loom_metal_metallib_put_u16(&cursor, versions.file_bugfix);
  loom_metal_metallib_put_u8(&cursor, LOOM_METAL_METALLIB_FILE_TYPE_EXECUTABLE);
  loom_metal_metallib_put_u8(
      &cursor,
      (uint8_t)(LOOM_METAL_METALLIB_PLATFORM_FLAG_64BIT | versions.platform));
  loom_metal_metallib_put_u16(&cursor, versions.os_major);
  loom_metal_metallib_put_u8(&cursor, versions.os_minor);
  loom_metal_metallib_put_u8(&cursor, versions.os_update);
  loom_metal_metallib_put_u64(&cursor, file_size);
  loom_metal_metallib_put_u64(&cursor, function_list_offset);
  // The recorded function list size covers the entries only.
  loom_metal_metallib_put_u64(&cursor, entries_size);
  loom_metal_metallib_put_u64(&cursor, public_metadata_offset);
  loom_metal_metallib_put_u64(&cursor, metadata_size);
  loom_metal_metallib_put_u64(&cursor, private_metadata_offset);
  loom_metal_metallib_put_u64(&cursor, metadata_size);
  loom_metal_metallib_put_u64(&cursor, module_list_offset);
  loom_metal_metallib_put_u64(&cursor, module_list_size);
  IREE_ASSERT_EQ(cursor.position - data, LOOM_METAL_METALLIB_HEADER_SIZE);

  // Function list.
  loom_metal_metallib_put_u32(&cursor, (uint32_t)function_count);
  for (iree_host_size_t i = 0; i < function_count; ++i) {
    const loom_metal_metallib_function_t* function = &functions[i];
    const iree_const_byte_span_t module = modules[function->module_index];
    loom_sha256_t hash;
    loom_sha256_compute(module, &hash);
    const uint8_t* entry_start = cursor.position;
    loom_metal_metallib_put_u32(
        &cursor, (uint32_t)loom_metal_metallib_entry_size(function->name));
    loom_metal_metallib_put_tag(&cursor, "NAME",
                                (uint16_t)(function->name.size + 1));
    loom_metal_metallib_put_bytes(&cursor, function->name.data,
                                  function->name.size);
    loom_metal_metallib_put_u8(&cursor, 0);
    loom_metal_metallib_put_tag(&cursor, "TYPE", 1);
    loom_metal_metallib_put_u8(&cursor, (uint8_t)function->type);
    loom_metal_metallib_put_tag(&cursor, "HASH",
                                LOOM_METAL_METALLIB_SHA256_SIZE);
    loom_metal_metallib_put_bytes(&cursor, hash.bytes,
                                  LOOM_METAL_METALLIB_SHA256_SIZE);
    loom_metal_metallib_put_tag(&cursor, "MDSZ", sizeof(uint64_t));
    loom_metal_metallib_put_u64(&cursor, module.data_length);
    loom_metal_metallib_put_tag(&cursor, "OFFT", 3 * sizeof(uint64_t));
    loom_metal_metallib_put_u64(
        &cursor, (uint64_t)i * LOOM_METAL_METALLIB_EMPTY_METADATA_SIZE);
    loom_metal_metallib_put_u64(
        &cursor, (uint64_t)i * LOOM_METAL_METALLIB_EMPTY_METADATA_SIZE);
    loom_metal_metallib_put_u64(&cursor,
                                module_offsets[function->module_index]);
    loom_metal_metallib_put_tag(&cursor, "VERS", 4 * sizeof(uint16_t));
    loom_metal_metallib_put_u16(&cursor, versions.air_major);
    loom_metal_metallib_put_u16(&cursor, versions.air_minor);
    loom_metal_metallib_put_u16(&cursor, versions.language_major);
    loom_metal_metallib_put_u16(&cursor, versions.language_minor);
    loom_metal_metallib_put_end(&cursor);
    IREE_ASSERT_EQ((iree_host_size_t)(cursor.position - entry_start),
                   loom_metal_metallib_entry_size(function->name));
    (void)entry_start;
  }
  // Header-extension tag list.
  loom_metal_metallib_put_end(&cursor);

  // Public then private metadata: empty lists for every function.
  for (int list = 0; list < 2; ++list) {
    for (iree_host_size_t i = 0; i < function_count; ++i) {
      loom_metal_metallib_put_u32(&cursor,
                                  LOOM_METAL_METALLIB_EMPTY_METADATA_SIZE);
      loom_metal_metallib_put_end(&cursor);
    }
  }

  // Module list.
  for (iree_host_size_t i = 0; i < module_count; ++i) {
    loom_metal_metallib_put_bytes(&cursor, modules[i].data,
                                  modules[i].data_length);
  }
  IREE_ASSERT_EQ((uint64_t)(cursor.position - data), file_size);

  iree_allocator_free(allocator, module_offsets);
  *out_contents = iree_make_byte_span(data, (iree_host_size_t)file_size);
  return iree_ok_status();
}
