// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Metal library (metallib) container writer.
//
// A metallib holds wrapped AIR bitcode modules and a function table naming the
// entry points in them. The container records, for each function, its name,
// kind, the SHA-256 of its module bytes, and the AIR and Metal language
// versions the module was produced for. The Metal shader cache keys compiled
// pipelines on the module hash, so the hash must match the stored bytes.

#ifndef LOOM_TARGET_EMIT_METAL_METALLIB_H_
#define LOOM_TARGET_EMIT_METAL_METALLIB_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Container header magic.
#define LOOM_METAL_METALLIB_MAGIC "MTLB"
// Byte size of the fixed container header.
#define LOOM_METAL_METALLIB_HEADER_SIZE 0x58u

// Function kinds recorded in a function entry's TYPE tag.
typedef enum loom_metal_metallib_function_type_e {
  LOOM_METAL_METALLIB_FUNCTION_TYPE_VERTEX = 0,
  LOOM_METAL_METALLIB_FUNCTION_TYPE_FRAGMENT = 1,
  LOOM_METAL_METALLIB_FUNCTION_TYPE_KERNEL = 2,
} loom_metal_metallib_function_type_t;

// Operating system a library is built for. The target triple of the modules
// must name the same one: the visionOS simulator creates no pipeline otherwise.
typedef enum loom_metal_metallib_platform_e {
  LOOM_METAL_METALLIB_PLATFORM_MACOS = 1,
  LOOM_METAL_METALLIB_PLATFORM_VISIONOS = 11,
  LOOM_METAL_METALLIB_PLATFORM_VISIONOS_SIMULATOR = 12,
} loom_metal_metallib_platform_t;

// Platform and version stamps written into the container and each function
// entry.
typedef struct loom_metal_metallib_versions_t {
  // Platform of the deployment operating system.
  loom_metal_metallib_platform_t platform;
  // Container format version.
  uint16_t file_major;
  uint16_t file_minor;
  uint16_t file_bugfix;
  // Deployment operating system version.
  uint16_t os_major;
  uint8_t os_minor;
  uint8_t os_update;
  // AIR bitcode version of the stored modules.
  uint16_t air_major;
  uint16_t air_minor;
  // Metal language version of the stored modules.
  uint16_t language_major;
  uint16_t language_minor;
} loom_metal_metallib_versions_t;

// Versions accepted by macOS 26: container 1.2.9, AIR 2.8, Metal 4.0.
static inline loom_metal_metallib_versions_t
loom_metal_metallib_versions_macos26(void) {
  return (loom_metal_metallib_versions_t){
      .platform = LOOM_METAL_METALLIB_PLATFORM_MACOS,
      .file_major = 1,
      .file_minor = 2,
      .file_bugfix = 9,
      .os_major = 26,
      .os_minor = 0,
      .os_update = 0,
      .air_major = 2,
      .air_minor = 8,
      .language_major = 4,
      .language_minor = 0,
  };
}

// The macOS 26 versions on |platform|. The 26 releases of macOS and visionOS
// share the container, AIR and Metal versions.
static inline loom_metal_metallib_versions_t loom_metal_metallib_versions_os26(
    loom_metal_metallib_platform_t platform) {
  loom_metal_metallib_versions_t versions =
      loom_metal_metallib_versions_macos26();
  versions.platform = platform;
  return versions;
}

// One entry point stored in the library.
typedef struct loom_metal_metallib_function_t {
  // Function symbol name as it appears in the AIR module.
  iree_string_view_t name;
  // Function kind.
  loom_metal_metallib_function_type_t type;
  // Index into the module list holding the function's definition.
  uint32_t module_index;
} loom_metal_metallib_function_t;

// Builds a macOS metallib holding |modules| (each a complete wrapped AIR
// bitcode file) and the function table |functions|. Modules are stored in
// order; functions may share a module. Returns an allocator-owned buffer in
// |out_contents| that the caller frees with |allocator|.
iree_status_t loom_metal_metallib_build(
    loom_metal_metallib_versions_t versions,
    const iree_const_byte_span_t* modules, iree_host_size_t module_count,
    const loom_metal_metallib_function_t* functions,
    iree_host_size_t function_count, iree_allocator_t allocator,
    iree_byte_span_t* out_contents);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_EMIT_METAL_METALLIB_H_
