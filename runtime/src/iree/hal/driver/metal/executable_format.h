// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_METAL_EXECUTABLE_FORMAT_H_
#define IREE_HAL_DRIVER_METAL_EXECUTABLE_FORMAT_H_

#include "iree/base/api.h"
#include "iree/hal/executable.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Byte length of the hidden BDA dispatch root shared with the Vulkan BDA ABI.
#define IREE_HAL_METAL_BDA_ROOT_BYTE_LENGTH 32u

// Alignment of the device memory pool that backs workgroup storage requested
// by a workgroup_storage_pool metadata record.
#define IREE_HAL_METAL_WORKGROUP_STORAGE_ALIGNMENT 256u

// Pool descriptor written into buffer(0) at the offset named by a
// workgroup_storage_pool record. The pool holds |slot_count| slots of the
// record's byte length starting at |base_address|, followed by |slot_count|
// uint32_t occupancy words that are zero while their slot is free. Each
// workgroup claims a free slot when it starts and frees it when its last
// work-item exits, so the pool is independent of the dispatch grid and serves
// direct and indirect dispatches alike.
typedef struct iree_hal_metal_workgroup_storage_pool_descriptor_t {
  // GPU address of slot 0, aligned to
  // IREE_HAL_METAL_WORKGROUP_STORAGE_ALIGNMENT.
  uint64_t base_address;
  // Number of slots and of occupancy words.
  uint32_t slot_count;
  uint32_t reserved;
} iree_hal_metal_workgroup_storage_pool_descriptor_t;

// Metal Shading Language version requested by the executable header.
typedef enum iree_hal_metal_language_version_e {
  // MSL 3.2 (default).
  IREE_HAL_METAL_LANGUAGE_VERSION_3_2 = 0,
  // MSL 4.0.
  IREE_HAL_METAL_LANGUAGE_VERSION_4_0 = 1,
} iree_hal_metal_language_version_t;

// Floating-point math mode requested by the executable header.
typedef enum iree_hal_metal_math_mode_e {
  // Reassociation and contraction allowed; Inf/NaN semantics preserved
  // (default).
  IREE_HAL_METAL_MATH_MODE_RELAXED = 0,
  // IEEE-conforming math.
  IREE_HAL_METAL_MATH_MODE_SAFE = 1,
  // Assumes no Inf/NaN.
  IREE_HAL_METAL_MATH_MODE_FAST = 2,
} iree_hal_metal_math_mode_t;

// Per-binding requirements reflected from the binding.<ordinal> records.
typedef struct iree_hal_metal_bda_binding_requirement_t {
  // Minimum device address alignment required by the shader.
  uint32_t minimum_alignment;
  // Minimum buffer range byte length required by the shader.
  uint64_t minimum_length;
} iree_hal_metal_bda_binding_requirement_t;

// Compact logical parameter retained from the parameters record.
typedef struct iree_hal_metal_bda_parameter_t {
  // HAL-visible parameter kind.
  iree_hal_executable_function_parameter_type_t type;
  // Logical byte length excluding raw-BDA slot padding; ignored for bindings.
  uint8_t size;
  // HAL constants-table byte offset or binding ordinal, depending on type.
  uint16_t offset;
} iree_hal_metal_bda_parameter_t;
static_assert(sizeof(iree_hal_metal_bda_parameter_t) == 4,
              "Metal BDA parameters must remain compact");

// Dispatch metadata for one exported kernel function.
typedef struct iree_hal_metal_export_metadata_t {
  // Kernel function name borrowed from the executable source text.
  iree_string_view_t name;

  // Threadgroup size used for every dispatch of the export.
  uint32_t workgroup_size[3];

  // Required SIMD-group width, or zero when unconstrained.
  uint32_t subgroup_size;

  // Byte offset of iree_hal_vulkan_bda_dispatch_root_v1_t in buffer(0).
  uint32_t root_offset;

  // Byte length reserved for the hidden BDA root.
  uint32_t root_length;

  // Byte offset of the first HAL inline constant in buffer(0).
  uint32_t constant_offset;

  // Byte length of HAL inline constants accepted by the export.
  uint32_t constant_byte_length;

  // Byte offset in buffer(0) of the
  // iree_hal_metal_workgroup_storage_pool_descriptor_t; valid when
  // |workgroup_storage_byte_length| is nonzero.
  uint32_t workgroup_storage_offset;

  // Bytes of one workgroup storage pool slot, or zero when the export keeps
  // all workgroup storage in threadgroup memory.
  uint32_t workgroup_storage_byte_length;

  // Whether |binding_count| was explicitly declared.
  bool binding_count_known;

  // Number of HAL buffer bindings accepted by the export.
  uint16_t binding_count;

  // Number of entries in |binding_requirements| (zero or |binding_count|).
  iree_host_size_t binding_requirement_count;

  // Per-binding requirements owned by this metadata object.
  iree_hal_metal_bda_binding_requirement_t* binding_requirements;

  // Whether a parameters record was present.
  bool has_parameters;

  // Number of logical parameters in |parameters|.
  uint16_t parameter_count;

  // Logical parameters in source order, owned by this metadata object.
  iree_hal_metal_bda_parameter_t* parameters;
} iree_hal_metal_export_metadata_t;

// Parsed header and metadata of a Metal source executable.
typedef struct iree_hal_metal_executable_info_t {
  // Requested language version.
  iree_hal_metal_language_version_t language_version;

  // Requested math mode.
  iree_hal_metal_math_mode_t math_mode;

  // Executable text with any trailing NUL bytes removed: MSL source for source
  // executables, or only the metadata comment block for metallib executables.
  // Borrowed from the executable data.
  iree_string_view_t source;

  // Precompiled metallib container, or empty for source executables. A
  // metallib executable is the metadata comment block, one or more NUL bytes,
  // and the container bytes beginning with the "MTLB" magic. Borrowed from the
  // executable data.
  iree_const_byte_span_t library;

  // Number of exports in |exports|.
  iree_host_size_t export_count;

  // Exports in first-appearance order of their metadata records.
  iree_hal_metal_export_metadata_t* exports;
} iree_hal_metal_executable_info_t;

// Parses the metadata comment block of a Metal source executable.
//
// The executable is UTF-8 MSL text. Metadata lives in `//` comment lines that
// precede the first non-comment, non-blank line. Recognized lines:
//
//   // loom.metal.v1 [language=3.2|4.0] [math=safe|relaxed|fast]
//   // iree.metal.bda.v1[<name>].workgroup_size=<x>,<y>,<z>   (required)
//   // iree.metal.bda.v1[<name>].subgroup_size=<invocations>
//   // iree.metal.bda.v1[<name>].root=<byte_offset>,<byte_length>
//   // iree.metal.bda.v1[<name>].constant_offset=<byte_offset>
//   // iree.metal.bda.v1[<name>].constant_length=<byte_length>
//   // iree.metal.bda.v1[<name>].bindings=<count>
//   // iree.metal.bda.v1[<name>].workgroup_storage_pool=<byte_offset>,<bytes>
//   // iree.metal.bda.v1[<name>].binding.<ordinal>=<alignment>,<min_length>
//   // iree.metal.bda.parameters.v1[<name>]=<parameter>[;<parameter>...]
//
// The field grammar and validation rules are those of the Vulkan BDA records
// (see iree/hal/driver/vulkan/spirv.h) under the Metal namespace. Exports are
// the names appearing in `[name]` records; every export must declare a
// workgroup size. Unknown `loom.metal.v1` keys are ignored; malformed values of
// known keys fail.
//
// |executable_data| must remain live while |out_info| is used. On success the
// caller releases |out_info| with iree_hal_metal_executable_info_deinitialize.
// On failure |out_info| owns no storage.
iree_status_t iree_hal_metal_executable_info_parse(
    iree_const_byte_span_t executable_data, iree_allocator_t host_allocator,
    iree_hal_metal_executable_info_t* out_info);

// Releases storage owned by |info|.
void iree_hal_metal_executable_info_deinitialize(
    iree_hal_metal_executable_info_t* info, iree_allocator_t host_allocator);

// Layout of the workgroup storage pool of an export with a
// workgroup_storage_pool record.
typedef struct iree_hal_metal_workgroup_storage_pool_layout_t {
  // Number of slots: enough for every threadgroup of the export's workgroup
  // size that the device can keep resident.
  uint32_t slot_count;
  // Byte offset of the occupancy words: slot_count * slot byte length.
  uint64_t occupancy_offset;
  // Total byte length: the slots followed by slot_count uint32_t words.
  uint64_t byte_length;
} iree_hal_metal_workgroup_storage_pool_layout_t;

// Returns the pool layout for |metadata| on a device keeping at most
// |resident_thread_capacity| work-items resident.
iree_hal_metal_workgroup_storage_pool_layout_t
iree_hal_metal_workgroup_storage_pool_layout(
    const iree_hal_metal_export_metadata_t* metadata,
    uint32_t resident_thread_capacity);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_METAL_EXECUTABLE_FORMAT_H_
