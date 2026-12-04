// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/builtins.h"

#include <string.h>

// Threads per threadgroup used by every builtin dispatch.
#define IREE_HAL_METAL_BUILTIN_THREADGROUP_SIZE 256
// Upper bound on threadgroups per builtin dispatch; kernels stride over the
// remaining elements.
#define IREE_HAL_METAL_BUILTIN_MAX_THREADGROUPS 16384

// Parameter block passed with setBytes; mirrored by the MSL struct below.
typedef struct iree_hal_metal_transfer_params_t {
  uint64_t source_address;
  uint64_t target_address;
  // Row length in elements of the selected width.
  uint64_t row_length;
  uint64_t row_count;
  uint64_t slice_count;
  uint64_t source_row_stride;
  uint64_t source_slice_stride;
  uint64_t target_row_stride;
  uint64_t target_slice_stride;
  uint64_t element_count;
  uint32_t pattern;
  uint32_t reserved;
} iree_hal_metal_transfer_params_t;

static const char iree_hal_metal_builtins_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct transfer_params {\n"
    "  ulong source_address;\n"
    "  ulong target_address;\n"
    "  ulong row_length;\n"
    "  ulong row_count;\n"
    "  ulong slice_count;\n"
    "  ulong source_row_stride;\n"
    "  ulong source_slice_stride;\n"
    "  ulong target_row_stride;\n"
    "  ulong target_slice_stride;\n"
    "  ulong element_count;\n"
    "  uint pattern;\n"
    "  uint reserved;\n"
    "};\n"
    "static inline void locate(constant transfer_params& p, ulong i,\n"
    "                          thread ulong& x, thread ulong& y,\n"
    "                          thread ulong& z) {\n"
    "  x = i % p.row_length;\n"
    "  ulong yz = i / p.row_length;\n"
    "  y = yz % p.row_count;\n"
    "  z = yz / p.row_count;\n"
    "}\n"
    "template <typename T>\n"
    "static inline void copy_elements(constant transfer_params& p, ulong i,\n"
    "                                 ulong step) {\n"
    "  for (; i < p.element_count; i += step) {\n"
    "    ulong x, y, z;\n"
    "    locate(p, i, x, y, z);\n"
    "    ulong s = p.source_address + z * p.source_slice_stride +\n"
    "              y * p.source_row_stride + x * sizeof(T);\n"
    "    ulong t = p.target_address + z * p.target_slice_stride +\n"
    "              y * p.target_row_stride + x * sizeof(T);\n"
    "    *reinterpret_cast<device T*>(t) =\n"
    "        *reinterpret_cast<device const T*>(s);\n"
    "  }\n"
    "}\n"
    "template <typename T>\n"
    "static inline T fill_value(constant transfer_params& p, ulong x);\n"
    "template <>\n"
    "inline uchar fill_value<uchar>(constant transfer_params& p, ulong x) {\n"
    "  return uchar((p.pattern >> ((x & 3ul) * 8ul)) & 0xFFu);\n"
    "}\n"
    "template <>\n"
    "inline uint fill_value<uint>(constant transfer_params& p, ulong x) {\n"
    "  return p.pattern;\n"
    "}\n"
    "template <>\n"
    "inline uint4 fill_value<uint4>(constant transfer_params& p, ulong x) {\n"
    "  return uint4(p.pattern);\n"
    "}\n"
    "template <typename T>\n"
    "static inline void fill_elements(constant transfer_params& p, ulong i,\n"
    "                                 ulong step) {\n"
    "  for (; i < p.element_count; i += step) {\n"
    "    ulong x, y, z;\n"
    "    locate(p, i, x, y, z);\n"
    "    ulong t = p.target_address + z * p.target_slice_stride +\n"
    "              y * p.target_row_stride + x * sizeof(T);\n"
    "    *reinterpret_cast<device T*>(t) = fill_value<T>(p, x);\n"
    "  }\n"
    "}\n"
    "#define DEFINE_KERNELS(NAME, T)                                       \\\n"
    "  kernel void iree_hal_metal_copy_##NAME(                             \\\n"
    "      constant transfer_params& p [[buffer(0)]],                      \\\n"
    "      uint i [[thread_position_in_grid]],                             \\\n"
    "      uint n [[threads_per_grid]]) {                                  \\\n"
    "    copy_elements<T>(p, i, n);                                        \\\n"
    "  }                                                                   \\\n"
    "  kernel void iree_hal_metal_fill_##NAME(                             \\\n"
    "      constant transfer_params& p [[buffer(0)]],                      \\\n"
    "      uint i [[thread_position_in_grid]],                             \\\n"
    "      uint n [[threads_per_grid]]) {                                  \\\n"
    "    fill_elements<T>(p, i, n);                                        \\\n"
    "  }\n"
    "DEFINE_KERNELS(x1, uchar)\n"
    "DEFINE_KERNELS(x4, uint)\n"
    "DEFINE_KERNELS(x16, uint4)\n";

static const char* iree_hal_metal_builtin_width_suffix[] = {"x1", "x4", "x16"};
static const uint32_t iree_hal_metal_builtin_width_bytes[] = {1, 4, 16};

static iree_status_t iree_hal_metal_builtins_create_pipeline(
    id<MTLDevice> device, id<MTLLibrary> library, const char* name,
    id<MTLComputePipelineState>* out_pipeline) {
  id<MTLFunction> function =
      [[library newFunctionWithName:[NSString stringWithUTF8String:name]] autorelease];
  if (!function) {
    return iree_make_status(IREE_STATUS_INTERNAL, "Metal builtin function '%s' missing", name);
  }
  NSError* error = nil;
  *out_pipeline = [device newComputePipelineStateWithFunction:function error:&error];
  if (!*out_pipeline) {
    return iree_make_status(IREE_STATUS_INTERNAL, "Metal builtin pipeline '%s' failed: %s", name,
                            error ? [[error localizedDescription] UTF8String] : "unknown error");
  }
  return iree_ok_status();
}

iree_status_t iree_hal_metal_builtins_initialize(id<MTLDevice> device,
                                                 iree_hal_metal_builtins_t* out_builtins) {
  IREE_TRACE_ZONE_BEGIN(z0);
  memset(out_builtins, 0, sizeof(*out_builtins));
  iree_status_t status = iree_ok_status();
  @autoreleasepool {
    MTLCompileOptions* options = [[MTLCompileOptions new] autorelease];
    options.languageVersion = MTLLanguageVersion3_2;
    NSError* error = nil;
    id<MTLLibrary> library =
        [[device newLibraryWithSource:[NSString stringWithUTF8String:iree_hal_metal_builtins_source]
                              options:options
                                error:&error] autorelease];
    if (!library) {
      status =
          iree_make_status(IREE_STATUS_INTERNAL, "Metal builtin library failed to compile: %s",
                           error ? [[error localizedDescription] UTF8String] : "unknown error");
    }
    for (int i = 0; iree_status_is_ok(status) && i < IREE_HAL_METAL_BUILTIN_WIDTH_COUNT; ++i) {
      char name[64];
      snprintf(name, sizeof(name), "iree_hal_metal_fill_%s",
               iree_hal_metal_builtin_width_suffix[i]);
      status =
          iree_hal_metal_builtins_create_pipeline(device, library, name, &out_builtins->fill[i]);
      if (iree_status_is_ok(status)) {
        snprintf(name, sizeof(name), "iree_hal_metal_copy_%s",
                 iree_hal_metal_builtin_width_suffix[i]);
        status =
            iree_hal_metal_builtins_create_pipeline(device, library, name, &out_builtins->copy[i]);
      }
    }
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_metal_builtins_deinitialize(out_builtins);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

void iree_hal_metal_builtins_deinitialize(iree_hal_metal_builtins_t* builtins) {
  for (int i = 0; i < IREE_HAL_METAL_BUILTIN_WIDTH_COUNT; ++i) {
    [builtins->fill[i] release];
    [builtins->copy[i] release];
  }
  memset(builtins, 0, sizeof(*builtins));
}

// Returns the widest element whose size divides every value in |values|.
static iree_hal_metal_builtin_width_t iree_hal_metal_select_width(const uint64_t* values,
                                                                  iree_host_size_t count) {
  uint64_t bits = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    bits |= values[i];
  }
  if ((bits & 15) == 0) {
    return IREE_HAL_METAL_BUILTIN_WIDTH_16;
  }
  if ((bits & 3) == 0) {
    return IREE_HAL_METAL_BUILTIN_WIDTH_4;
  }
  return IREE_HAL_METAL_BUILTIN_WIDTH_1;
}

static void iree_hal_metal_builtins_dispatch(id<MTLComputeCommandEncoder> encoder,
                                             id<MTLComputePipelineState> pipeline,
                                             const iree_hal_metal_transfer_params_t* params) {
  const uint64_t group_size = IREE_HAL_METAL_BUILTIN_THREADGROUP_SIZE;
  uint64_t group_count = (params->element_count + group_size - 1) / group_size;
  if (group_count > IREE_HAL_METAL_BUILTIN_MAX_THREADGROUPS) {
    group_count = IREE_HAL_METAL_BUILTIN_MAX_THREADGROUPS;
  }
  [encoder setComputePipelineState:pipeline];
  [encoder setBytes:params length:sizeof(*params) atIndex:0];
  [encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)group_count, 1, 1)
          threadsPerThreadgroup:MTLSizeMake((NSUInteger)group_size, 1, 1)];
}

// Collapses linear geometry into a single row so element widths are chosen by
// total length rather than row length.
static void iree_hal_metal_normalize_region(iree_hal_transfer_region_t* region) {
  if (iree_hal_transfer_range_is_linear(region->row_length, region->row_count, region->slice_count,
                                        &region->source_strides) &&
      iree_hal_transfer_range_is_linear(region->row_length, region->row_count, region->slice_count,
                                        &region->target_strides)) {
    region->row_length = iree_hal_transfer_region_length(region);
    region->row_count = 1;
    region->slice_count = 1;
  }
  if (region->row_count <= 1) {
    region->source_strides.row_stride = 0;
    region->target_strides.row_stride = 0;
  }
  if (region->slice_count <= 1) {
    region->source_strides.slice_stride = 0;
    region->target_strides.slice_stride = 0;
  }
}

void iree_hal_metal_builtins_encode_copy(const iree_hal_metal_builtins_t* builtins,
                                         id<MTLComputeCommandEncoder> encoder,
                                         uint64_t source_address, uint64_t target_address,
                                         const iree_hal_transfer_region_t* region) {
  iree_hal_transfer_region_t r = *region;
  if (iree_hal_transfer_region_length(&r) == 0) {
    return;
  }
  iree_hal_metal_normalize_region(&r);
  const uint64_t alignment_values[] = {
      source_address,
      target_address,
      r.row_length,
      r.source_strides.row_stride,
      r.source_strides.slice_stride,
      r.target_strides.row_stride,
      r.target_strides.slice_stride,
  };
  const iree_hal_metal_builtin_width_t width =
      iree_hal_metal_select_width(alignment_values, IREE_ARRAYSIZE(alignment_values));
  const uint32_t width_bytes = iree_hal_metal_builtin_width_bytes[width];
  iree_hal_metal_transfer_params_t params = {
      .source_address = source_address,
      .target_address = target_address,
      .row_length = r.row_length / width_bytes,
      .row_count = r.row_count,
      .slice_count = r.slice_count,
      .source_row_stride = r.source_strides.row_stride,
      .source_slice_stride = r.source_strides.slice_stride,
      .target_row_stride = r.target_strides.row_stride,
      .target_slice_stride = r.target_strides.slice_stride,
  };
  params.element_count = params.row_length * r.row_count * r.slice_count;
  iree_hal_metal_builtins_dispatch(encoder, builtins->copy[width], &params);
}

void iree_hal_metal_builtins_encode_fill(const iree_hal_metal_builtins_t* builtins,
                                         id<MTLComputeCommandEncoder> encoder,
                                         uint64_t target_address,
                                         const iree_hal_fill_region_t* region, uint32_t pattern,
                                         iree_host_size_t pattern_length) {
  (void)pattern_length;
  iree_hal_transfer_region_t r = {
      .row_length = region->row_length,
      .row_count = region->row_count,
      .slice_count = region->slice_count,
      .source_strides =
          {
              .row_stride = region->row_length,
              .slice_stride = region->row_length * region->row_count,
          },
      .target_strides = region->target_strides,
  };
  if (iree_hal_transfer_region_length(&r) == 0) {
    return;
  }
  iree_hal_metal_normalize_region(&r);
  const uint64_t alignment_values[] = {
      target_address,
      r.row_length,
      r.target_strides.row_stride,
      r.target_strides.slice_stride,
  };
  const iree_hal_metal_builtin_width_t width =
      iree_hal_metal_select_width(alignment_values, IREE_ARRAYSIZE(alignment_values));
  const uint32_t width_bytes = iree_hal_metal_builtin_width_bytes[width];
  iree_hal_metal_transfer_params_t params = {
      .target_address = target_address,
      .row_length = r.row_length / width_bytes,
      .row_count = r.row_count,
      .slice_count = r.slice_count,
      .target_row_stride = r.target_strides.row_stride,
      .target_slice_stride = r.target_strides.slice_stride,
      .pattern = pattern,
  };
  params.element_count = params.row_length * r.row_count * r.slice_count;
  iree_hal_metal_builtins_dispatch(encoder, builtins->fill[width], &params);
}
