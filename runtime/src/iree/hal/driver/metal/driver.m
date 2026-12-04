// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#import <Metal/Metal.h>

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "iree/hal/driver/metal/api.h"
#include "iree/hal/driver/metal/device.h"

// Device identifiers are MTLDevice.registryID values.

typedef struct iree_hal_metal_driver_t {
  iree_hal_resource_t resource;
  iree_allocator_t host_allocator;
  iree_string_view_t identifier;
  iree_hal_metal_driver_options_t options;
  // + trailing identifier storage
} iree_hal_metal_driver_t;

static const iree_hal_driver_vtable_t iree_hal_metal_driver_vtable;

static iree_hal_metal_driver_t* iree_hal_metal_driver_cast(iree_hal_driver_t* base_value) {
  IREE_HAL_ASSERT_TYPE(base_value, &iree_hal_metal_driver_vtable);
  return (iree_hal_metal_driver_t*)base_value;
}

IREE_API_EXPORT void iree_hal_metal_driver_options_initialize(
    iree_hal_metal_driver_options_t* out_options) {
  memset(out_options, 0, sizeof(*out_options));
}

IREE_API_EXPORT iree_status_t iree_hal_metal_driver_create(
    iree_string_view_t identifier, const iree_hal_metal_driver_options_t* options,
    iree_allocator_t host_allocator, iree_hal_driver_t** out_driver) {
  IREE_ASSERT_ARGUMENT(options);
  IREE_ASSERT_ARGUMENT(out_driver);
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_driver = NULL;
  iree_hal_metal_driver_t* driver = NULL;
  const iree_host_size_t total_size = sizeof(*driver) + identifier.size;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(host_allocator, total_size, (void**)&driver));
  iree_hal_resource_initialize(&iree_hal_metal_driver_vtable, &driver->resource);
  driver->host_allocator = host_allocator;
  iree_string_view_append_to_buffer(identifier, &driver->identifier,
                                    (char*)driver + total_size - identifier.size);
  memcpy(&driver->options, options, sizeof(*options));
  *out_driver = (iree_hal_driver_t*)driver;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_hal_metal_driver_destroy(iree_hal_driver_t* base_driver) {
  iree_hal_metal_driver_t* driver = iree_hal_metal_driver_cast(base_driver);
  iree_allocator_free(driver->host_allocator, driver);
}

// Returns a retained array of every Metal device.
static NSArray<id<MTLDevice>>* iree_hal_metal_copy_devices(void) { return MTLCopyAllDevices(); }

static iree_status_t iree_hal_metal_driver_query_available_devices(
    iree_hal_driver_t* base_driver, iree_string_view_t driver_name, iree_allocator_t host_allocator,
    iree_host_size_t* out_device_info_count, iree_hal_device_info_t** out_device_infos) {
  *out_device_info_count = 0;
  *out_device_infos = NULL;
  iree_status_t status = iree_ok_status();
  @autoreleasepool {
    NSArray<id<MTLDevice>>* devices = [iree_hal_metal_copy_devices() autorelease];
    const iree_host_size_t device_count = devices.count;
    // Strings live after the info array: a 16 digit path and the name.
    iree_host_size_t total_size = device_count * sizeof(iree_hal_device_info_t);
    for (iree_host_size_t i = 0; i < device_count; ++i) {
      total_size += 17 + strlen([devices[i].name UTF8String]) + 1;
    }
    iree_hal_device_info_t* infos = NULL;
    if (device_count) {
      status = iree_allocator_malloc(host_allocator, total_size, (void**)&infos);
    }
    if (iree_status_is_ok(status) && device_count) {
      char* strings = (char*)(infos + device_count);
      for (iree_host_size_t i = 0; i < device_count; ++i) {
        id<MTLDevice> device = devices[i];
        infos[i].device_id = (iree_hal_device_id_t)device.registryID;
        const int path_length = snprintf(strings, 17, "%016" PRIx64, (uint64_t)device.registryID);
        infos[i].path = iree_make_string_view(strings, (size_t)path_length);
        strings += path_length + 1;
        const char* name = [device.name UTF8String];
        const size_t name_length = strlen(name);
        memcpy(strings, name, name_length + 1);
        infos[i].name = iree_make_string_view(strings, name_length);
        strings += name_length + 1;
      }
      *out_device_info_count = device_count;
      *out_device_infos = infos;
    }
  }
  return status;
}

static iree_status_t iree_hal_metal_driver_dump_device_info(iree_hal_driver_t* base_driver,
                                                            iree_hal_device_id_t device_id,
                                                            iree_string_builder_t* builder) {
  iree_status_t status = iree_ok_status();
  @autoreleasepool {
    NSArray<id<MTLDevice>>* devices = [iree_hal_metal_copy_devices() autorelease];
    for (id<MTLDevice> device in devices) {
      if ((iree_hal_device_id_t)device.registryID != device_id) {
        continue;
      }
      status = iree_string_builder_append_format(
          builder,
          "- gpu-name: %s\n"
          "- registry-id: %016" PRIx64 "\n"
          "- unified-memory: %s\n"
          "- recommended-max-working-set-size: %" PRIu64 "\n"
          "- max-buffer-length: %" PRIu64 "\n"
          "- max-threadgroup-memory-length: %" PRIu64 "\n"
          "- executable-target: metal:msl3.2+bda\n",
          [device.name UTF8String], (uint64_t)device.registryID,
          device.hasUnifiedMemory ? "true" : "false", (uint64_t)device.recommendedMaxWorkingSetSize,
          (uint64_t)device.maxBufferLength, (uint64_t)device.maxThreadgroupMemoryLength);
      break;
    }
  }
  return status;
}

static iree_status_t iree_hal_metal_driver_create_device_internal(
    iree_hal_metal_driver_t* driver, id<MTLDevice> device,
    const iree_hal_device_create_params_t* create_params, iree_allocator_t host_allocator,
    iree_hal_device_t** out_device) {
  if (!device) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE, "no Metal device is available");
  }
  return iree_hal_metal_device_create(driver->identifier, device, create_params, host_allocator,
                                      out_device);
}

static iree_status_t iree_hal_metal_driver_create_device_by_id(
    iree_hal_driver_t* base_driver, iree_hal_device_id_t device_id, iree_host_size_t param_count,
    const iree_string_pair_t* params, const iree_hal_device_create_params_t* create_params,
    iree_allocator_t host_allocator, iree_hal_device_t** out_device) {
  iree_hal_metal_driver_t* driver = iree_hal_metal_driver_cast(base_driver);
  iree_status_t status = iree_ok_status();
  @autoreleasepool {
    id<MTLDevice> device = nil;
    if (device_id == IREE_HAL_DEVICE_ID_DEFAULT) {
      device = [MTLCreateSystemDefaultDevice() autorelease];
    } else {
      NSArray<id<MTLDevice>>* devices = [iree_hal_metal_copy_devices() autorelease];
      for (id<MTLDevice> candidate in devices) {
        if ((iree_hal_device_id_t)candidate.registryID == device_id) {
          device = candidate;
          break;
        }
      }
    }
    status = iree_hal_metal_driver_create_device_internal(driver, device, create_params,
                                                          host_allocator, out_device);
  }
  return status;
}

static iree_status_t iree_hal_metal_driver_create_device_by_path(
    iree_hal_driver_t* base_driver, iree_string_view_t driver_name, iree_string_view_t device_path,
    iree_host_size_t param_count, const iree_string_pair_t* params,
    const iree_hal_device_create_params_t* create_params, iree_allocator_t host_allocator,
    iree_hal_device_t** out_device) {
  iree_hal_metal_driver_t* driver = iree_hal_metal_driver_cast(base_driver);
  if (iree_string_view_is_empty(device_path)) {
    return iree_hal_metal_driver_create_device_by_id(base_driver, IREE_HAL_DEVICE_ID_DEFAULT,
                                                     param_count, params, create_params,
                                                     host_allocator, out_device);
  }
  iree_status_t status = iree_ok_status();
  @autoreleasepool {
    NSArray<id<MTLDevice>>* devices = [iree_hal_metal_copy_devices() autorelease];
    id<MTLDevice> device = nil;
    uint64_t index = 0;
    if (device_path.size == 16) {
      // A 16-digit hexadecimal registry ID.
      char path[17] = {0};
      memcpy(path, device_path.data, 16);
      char* end = NULL;
      const uint64_t registry_id = strtoull(path, &end, 16);
      if (end == path + 16) {
        for (id<MTLDevice> candidate in devices) {
          if (candidate.registryID == registry_id) {
            device = candidate;
            break;
          }
        }
      }
    } else if (iree_string_view_atoi_uint64(device_path, &index)) {
      if (index < devices.count) {
        device = devices[(NSUInteger)index];
      }
    } else {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "Metal device path '%.*s' must be a 16-digit hexadecimal registry ID "
                           "or a decimal device index",
                           (int)device_path.size, device_path.data);
    }
    if (iree_status_is_ok(status) && !device) {
      status = iree_make_status(IREE_STATUS_NOT_FOUND, "Metal device '%.*s' not found",
                                (int)device_path.size, device_path.data);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_metal_driver_create_device_internal(driver, device, create_params,
                                                            host_allocator, out_device);
    }
  }
  return status;
}

static const iree_hal_driver_vtable_t iree_hal_metal_driver_vtable = {
    .destroy = iree_hal_metal_driver_destroy,
    .query_available_devices = iree_hal_metal_driver_query_available_devices,
    .dump_device_info = iree_hal_metal_driver_dump_device_info,
    .create_device_by_id = iree_hal_metal_driver_create_device_by_id,
    .create_device_by_path = iree_hal_metal_driver_create_device_by_path,
};
