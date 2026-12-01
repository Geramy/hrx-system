// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// THROWAWAY MEASUREMENT HARNESS (not for commit, uncommitted).
//
// Measures the first-party GPU-to-GPU latency/bandwidth curve on this machine.
// The device-group + shared-slab-pool recipe is taken verbatim from the
// sibling throwaway runtime/src/iree/hal/driver/amd/cts/peer_copy_test.cc
// (which established the byte-exact cross-device copy); only the timing loop
// and reporting are new here.
//
// Timing is HOST WALL CLOCK (iree_time_now, CLOCK_MONOTONIC ns) around
// submit + semaphore wait, because that end-to-end cost -- submission,
// DMA, and completion observation -- is exactly what the all-reduce design
// pays per sync point. A 256 B row is included to expose the fixed floor.
//
// All cases live in ONE gtest case: GPU open is exclusive per process, so a
// second SetUp in the same binary fails with EBUSY.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/cts/util/registry.h"
#include "iree/hal/driver/amd/gpu/cts/testdata.h"
#include "iree/hal/driver/amd/gpu/target/identity.h"
#include "iree/hal/driver/amd/registration/driver_module.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal::amd::cts {
namespace {

constexpr iree_device_size_t kMaxBufferSize = 16u * 1024u * 1024u;

struct SizePoint {
  const char* label;
  iree_device_size_t bytes;
  int warmup;
  int iters;
};

// Spans the real all-reduce range: B x 2304 x 2B is 4.5 KiB at B=1,
// 144 KiB at B=32, 576 KiB at B=128. 256 B is the fixed-overhead floor;
// 4/16 MiB establish the asymptote.
constexpr SizePoint kSizes[] = {
    {"256 B", 256, 100, 1000},
    {"4 KiB", 4u * 1024u, 100, 1000},
    {"16 KiB", 16u * 1024u, 100, 1000},
    {"64 KiB", 64u * 1024u, 100, 1000},
    {"144 KiB", 144u * 1024u, 100, 1000},
    {"256 KiB", 256u * 1024u, 100, 1000},
    {"576 KiB", 576u * 1024u, 50, 500},
    {"1 MiB", 1024u * 1024u, 50, 300},
    {"4 MiB", 4u * 1024u * 1024u, 20, 100},
    {"16 MiB", 16u * 1024u * 1024u, 20, 50},
};

void Report(const char* what, iree_status_t status) {
  if (iree_status_is_ok(status)) {
    fprintf(stderr, "[bw] %s: OK\n", what);
    return;
  }
  char* buffer = nullptr;
  iree_host_size_t length = 0;
  const iree_allocator_t allocator = iree_allocator_system();
  if (iree_status_to_string(status, &allocator, &buffer, &length)) {
    fprintf(stderr, "[bw] %s: %.*s\n", what, (int)length, buffer);
    iree_allocator_free(allocator, buffer);
  } else {
    fprintf(stderr, "[bw] %s: code=%d\n", what, (int)iree_status_code(status));
  }
}

struct Stats {
  double median_ns;
  double min_ns;
  double max_ns;
  double p90_ns;
  int n;
};

Stats Summarize(std::vector<int64_t>& samples) {
  Stats s = {};
  if (samples.empty()) return s;
  std::sort(samples.begin(), samples.end());
  s.n = (int)samples.size();
  s.min_ns = (double)samples.front();
  s.max_ns = (double)samples.back();
  s.median_ns = (double)samples[samples.size() / 2];
  s.p90_ns = (double)samples[(size_t)((double)samples.size() * 0.9)];
  return s;
}

// GiB/s from bytes moved and nanoseconds elapsed.
double GiBs(iree_device_size_t bytes, double ns) {
  if (ns <= 0.0) return 0.0;
  return ((double)bytes / (1024.0 * 1024.0 * 1024.0)) / (ns / 1e9);
}

class PeerBandwidthBenchmark : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_hal_driver_registry_t* registry = nullptr;
    IREE_ASSERT_OK(
        iree_hal_driver_registry_allocate(iree_allocator_system(), &registry));
    iree_hal_driver_t* driver = nullptr;
    iree_status_t status = iree_hal_amd_driver_module_register(registry);
    if (iree_status_is_ok(status)) {
      status = iree_hal_driver_registry_acquire_driver(registry, IREE_SV("rdna"),
                                                       &driver);
    }
    if (!iree_status_is_ok(status)) {
      iree_hal_driver_registry_free(registry);
      Report("acquire rdna driver", status);
      iree_status_ignore(status);
      GTEST_SKIP() << "no rdna driver";
    }

    iree_host_size_t count = 0;
    iree_hal_device_info_t* infos = nullptr;
    IREE_ASSERT_OK(iree_hal_driver_query_available_devices(
        driver, IREE_SV("rdna"), iree_allocator_system(), &count, &infos));
    std::vector<std::string> paths;
    for (iree_host_size_t i = 0; i < count; ++i) {
      paths.emplace_back(infos[i].path.data, infos[i].path.size);
      fprintf(stderr, "[bw] rdna device %zu path='%s'\n", (size_t)i,
              paths.back().c_str());
    }
    iree_allocator_free(iree_allocator_system(), infos);
    if (count < 2) {
      iree_hal_driver_release(driver);
      iree_hal_driver_registry_free(registry);
      GTEST_SKIP() << "need two rdna endpoints, found " << count;
    }

    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &proactors_));
    for (int i = 0; i < 2; ++i) {
      auto params = iree_hal_device_create_params_default();
      params.proactor_pool = proactors_;
      IREE_ASSERT_OK(iree_hal_driver_create_device_by_path(
          driver, IREE_SV("rdna"), iree_make_cstring_view(paths[i].c_str()), 0,
          nullptr, &params, iree_allocator_system(), &devices_[i]));
    }
    iree_hal_driver_release(driver);
    iree_hal_driver_registry_free(registry);

    IREE_ASSERT_OK(iree_async_frontier_tracker_create(
        iree_async_frontier_tracker_options_default(), iree_allocator_system(),
        &tracker_));
    iree_hal_device_group_builder_t builder;
    iree_hal_device_group_builder_initialize(&builder, tracker_);
    iree_status_t gs =
        iree_hal_device_group_builder_add_device(&builder, devices_[0]);
    if (iree_status_is_ok(gs)) {
      gs = iree_hal_device_group_builder_add_device(&builder, devices_[1]);
    }
    if (iree_status_is_ok(gs)) {
      gs = iree_hal_device_group_builder_finalize(&builder,
                                                  iree_allocator_system(),
                                                  &group_);
    }
    iree_hal_device_group_builder_deinitialize(&builder);
    IREE_ASSERT_OK(gs);
    ASSERT_EQ(iree_hal_device_group_device_count(group_), 2u);

    const char* engine = getenv("PEER_BW_ENGINE");
    const bool sdma = engine && !strcmp(engine, "sdma");
    for (int i = 0; i < 2; ++i) {
      if (sdma) {
        ASSERT_NO_FATAL_FAILURE(SelectSdmaQueue(i));
      } else {
        ASSERT_NO_FATAL_FAILURE(SelectTransferQueue(i));
      }
    }

    // Persistent semaphores: creating one per iteration would charge
    // allocation to the measurement.
    for (int i = 0; i < 2; ++i) {
      IREE_ASSERT_OK(iree_hal_semaphore_create(
          devices_[i], IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
          IREE_HAL_SEMAPHORE_FLAG_NONE, &semaphores_[i]));
    }
  }

  void TearDown() override {
    for (auto* e : executables_) iree_hal_executable_release(e);
    for (auto* e : peer_executables_) iree_hal_executable_release(e);
    for (auto* s : compute_semaphores_) iree_hal_semaphore_release(s);
    for (auto* s : semaphores_) iree_hal_semaphore_release(s);
    for (auto* b : buffers_) iree_hal_buffer_release(b);
    for (auto* p : pools_) iree_hal_pool_release(p);
    for (auto* q : acquired_queues_) iree_hal_queue_release(q);
    iree_hal_device_group_release(group_);
    for (auto* d : devices_) iree_hal_device_release(d);
    iree_async_frontier_tracker_release(tracker_);
    iree_async_proactor_pool_release(proactors_);
  }

  void SelectTransferQueue(int index) {
    const auto* spec =
        iree_hal_device_spec_queues(iree_hal_device_spec(devices_[index]));
    for (iree_host_size_t i = 0; i < spec->family_count; ++i) {
      if (spec->families[i].provisioned_queue_count == 0) continue;
      if (!iree_all_bits_set(spec->families[i].role_flags,
                             IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER)) {
        continue;
      }
      queues_[index] =
          iree_hal_device_queue(devices_[index], (iree_hal_queue_family_ordinal_t)i, 0);
      families_[index] = iree_hal_device_queue_family(devices_[index], i);
      family_ordinals_[index] = (iree_hal_queue_family_ordinal_t)i;
      provisioned_[index] = spec->families[i].provisioned_queue_count;
      fprintf(stderr,
              "[bw] device %d transfer family ordinal=%zu roles=0x%x "
              "provisioned=%u\n",
              index, (size_t)i, spec->families[i].role_flags,
              spec->families[i].provisioned_queue_count);
      return;
    }
    GTEST_SKIP() << "device " << index << " has no transfer queue family";
  }

  // A native SDMA family provisions no queues up front, so the zero-queue skip
  // in SelectTransferQueue can never reach one: it has to be acquired.
  void SelectSdmaQueue(int index) {
    const auto* spec =
        iree_hal_device_spec_queues(iree_hal_device_spec(devices_[index]));
    for (iree_host_size_t i = 0; i < spec->family_count; ++i) {
      const auto roles = spec->families[i].role_flags;
      if (!iree_all_bits_set(roles, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER) ||
          iree_all_bits_set(roles, IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH)) {
        continue;
      }
      const iree_hal_queue_family_t* family =
          iree_hal_device_queue_family(devices_[index], i);
      iree_hal_queue_params_t params;
      iree_hal_queue_params_initialize(&params);
      iree_hal_queue_t* queue = nullptr;
      IREE_ASSERT_OK(iree_hal_queue_acquire(
          const_cast<iree_hal_queue_family_t*>(family), &params, &queue));
      acquired_queues_[index] = queue;
      queues_[index] = queue;
      families_[index] = family;
      fprintf(stderr, "[bw] device %d sdma family ordinal=%zu roles=0x%x\n",
              index, (size_t)i, roles);
      return;
    }
    GTEST_SKIP() << "device " << index << " has no native SDMA family";
  }

  // Pool scoped to BOTH devices' transfer families, placed on |device_index|.
  iree_status_t CreateSharedPool(int device_index, iree_hal_pool_t** out_pool) {
    *out_pool = nullptr;
    iree_hal_pool_family_access_t families[2] = {};
    for (int i = 0; i < 2; ++i) {
      families[i].family = families_[i];
      families[i].usage = IREE_HAL_BUFFER_USAGE_TRANSFER;
    }
    const iree_hal_pool_scope_t scope = {2, families};
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.placement = PlacementFor(device_index);
    options.trace_name = IREE_SV("peer.bandwidth");
    iree_hal_pool_t* pool = nullptr;
    IREE_RETURN_IF_ERROR(iree_hal_slab_pool_create(
        group_, scope, &options, iree_allocator_system(), &pool));
    pools_.push_back(pool);
    *out_pool = pool;
    return iree_ok_status();
  }

  iree_hal_pool_placement_t PlacementFor(int device_index) {
    const auto* topology = iree_hal_device_group_topology(group_);
    for (iree_host_size_t i = 0; i < iree_hal_topology_node_count(topology);
         ++i) {
      const auto* node = iree_hal_topology_node_at(topology, i);
      if (node->kind == IREE_HAL_TOPOLOGY_NODE_KIND_PHYSICAL_DEVICE &&
          node->device_ordinal == (uint32_t)device_index) {
        return iree_hal_pool_placement_t{IREE_HAL_POOL_PLACEMENT_REQUIRED,
                                         node->ordinal};
      }
    }
    return iree_hal_pool_placement_t{IREE_HAL_POOL_PLACEMENT_AUTOMATIC, 0};
  }

  iree_hal_buffer_t* Allocate(iree_hal_pool_t* pool) {
    iree_hal_buffer_t* buffer = nullptr;
    IREE_EXPECT_OK(iree_hal_pool_allocate_buffer(
        pool, iree_hal_make_pool_reservation_request(kMaxBufferSize, 4096),
        iree_infinite_timeout(), &buffer));
    if (buffer) buffers_.push_back(buffer);
    return buffer;
  }

  // ---- single submissions, host-observed completion ----

  // One copy on |queue_index|, signalling that device's semaphore; waits.
  iree_status_t OneWay(int queue_index, iree_hal_buffer_t* src,
                       iree_hal_buffer_t* dst, iree_device_size_t length) {
    uint64_t payload = ++counters_[queue_index];
    const iree_hal_semaphore_list_t signal = {
        1, &semaphores_[queue_index], &payload};
    const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
    IREE_RETURN_IF_ERROR(iree_hal_queue_copy_linear(
        queues_[queue_index], none, signal, src, 0, dst, 0, length,
        /*barriers=*/nullptr, IREE_HAL_COPY_FLAG_NONE));
    return iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                        IREE_ASYNC_WAIT_FLAG_NONE);
  }

  // Reduce-shaped exchange: copy out on dev0's queue, copy back on dev1's
  // queue ordered by dev0's semaphore ON THE DEVICE, host waits only once at
  // the end. This is the unit the design pays 48 times per token.
  iree_status_t RoundTripDeviceOrdered(iree_hal_buffer_t* a,
                                       iree_hal_buffer_t* b,
                                       iree_hal_buffer_t* c,
                                       iree_device_size_t length) {
    uint64_t out_payload = ++counters_[0];
    uint64_t back_payload = ++counters_[1];
    const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
    const iree_hal_semaphore_list_t out_signal = {1, &semaphores_[0],
                                                  &out_payload};
    const iree_hal_semaphore_list_t back_signal = {1, &semaphores_[1],
                                                   &back_payload};
    IREE_RETURN_IF_ERROR(iree_hal_queue_copy_linear(
        queues_[0], none, out_signal, a, 0, b, 0, length, nullptr,
        IREE_HAL_COPY_FLAG_NONE));
    IREE_RETURN_IF_ERROR(iree_hal_queue_copy_linear(
        queues_[1], out_signal, back_signal, b, 0, c, 0, length, nullptr,
        IREE_HAL_COPY_FLAG_NONE));
    return iree_hal_semaphore_list_wait(back_signal, iree_infinite_timeout(),
                                        IREE_ASYNC_WAIT_FLAG_NONE);
  }

  // Fallback if a cross-device queue wait is rejected: host relays ordering.
  iree_status_t RoundTripHostOrdered(iree_hal_buffer_t* a,
                                     iree_hal_buffer_t* b,
                                     iree_hal_buffer_t* c,
                                     iree_device_size_t length) {
    IREE_RETURN_IF_ERROR(OneWay(0, a, b, length));
    return OneWay(1, b, c, length);
  }

  iree_status_t Fill(int device_index, iree_hal_buffer_t* buffer,
                     uint32_t pattern, iree_device_size_t length) {
    uint64_t payload = ++counters_[device_index];
    const iree_hal_semaphore_list_t signal = {
        1, &semaphores_[device_index], &payload};
    const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
    IREE_RETURN_IF_ERROR(iree_hal_queue_fill_linear(
        queues_[device_index], none, signal, buffer, 0, length, &pattern,
        sizeof(pattern), nullptr, IREE_HAL_FILL_FLAG_NONE));
    return iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                        IREE_ASYNC_WAIT_FLAG_NONE);
  }

  iree_status_t Download(int device_index, iree_hal_buffer_t* source,
                         void* target, iree_device_size_t length) {
    uint64_t payload = ++counters_[device_index];
    const iree_hal_semaphore_list_t signal = {
        1, &semaphores_[device_index], &payload};
    const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
    IREE_RETURN_IF_ERROR(iree_hal_queue_download_linear(
        queues_[device_index], none, signal, source, 0, target, length,
        nullptr));
    return iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                        IREE_ASYNC_WAIT_FLAG_NONE);
  }

  // ---- compute-interleaved chain support (THROWAWAY) ----

  // 64 lanes x one 4 B word each; the spin kernel owns one word per lane.
  static constexpr iree_device_size_t kSpinBytes = 256;

  void SelectDispatchQueue(int index) {
    const auto* spec =
        iree_hal_device_spec_queues(iree_hal_device_spec(devices_[index]));
    for (iree_host_size_t i = 0; i < spec->family_count; ++i) {
      if (spec->families[i].provisioned_queue_count == 0) continue;
      if (!iree_all_bits_set(spec->families[i].role_flags,
                             IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH)) {
        continue;
      }
      dispatch_queues_[index] = iree_hal_device_queue(
          devices_[index], (iree_hal_queue_family_ordinal_t)i, 0);
      dispatch_families_[index] =
          iree_hal_device_queue_family(devices_[index], i);
      fprintf(stderr,
              "[ci] device %d dispatch family ordinal=%zu roles=0x%x "
              "provisioned=%u also_transfer=%d same_as_transfer_family=%d\n",
              index, (size_t)i, spec->families[i].role_flags,
              spec->families[i].provisioned_queue_count,
              iree_all_bits_set(spec->families[i].role_flags,
                                IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER)
                  ? 1
                  : 0,
              dispatch_families_[index] == families_[index] ? 1 : 0);
      return;
    }
    GTEST_SKIP() << "device " << index << " has no dispatch queue family";
  }

  void LoadSpin(int index) {
    const iree_hal_executable_target_selection_t selection = {
        .family = IREE_SV("amdgpu"),
        .kind_flags = IREE_HAL_EXECUTABLE_TARGET_KIND_FLAG_EXACT,
    };
    const auto gpu_target = iree_hal_device_spec_select_executable_target(
        iree_hal_device_spec(devices_[index]), &selection);
    ASSERT_EQ(gpu_target.outcome,
              IREE_HAL_EXECUTABLE_TARGET_SELECTION_OUTCOME_SELECTED);
    iree_hal_amd_gpu_target_identity_t identity;
    IREE_ASSERT_OK(iree_hal_amd_gpu_target_identity_parse_artifact_key(
        gpu_target.target->target_key, &identity));
    const auto images =
        iree::hal::cts::CtsRegistry::ListExecutableTargets("amd_cts_spin");
    const auto* image = gpu::cts::SelectExecutableTarget(images, identity);
    ASSERT_NE(image, nullptr);
    iree_hal_executable_load_params_t params;
    iree_hal_executable_load_params_initialize(&params);
    params.executable_data = image->data_fn(IREE_SV("spin_i32.bin"));
    IREE_ASSERT_OK(iree_hal_executable_load(
        iree_hal_queue_family(dispatch_queues_[index]), gpu_target.target,
        &params, &executables_[index]));
    IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
        executables_[index], IREE_SV("spin_i32"), &functions_[index]));
    fprintf(stderr, "[ci] device %d loaded spin_i32 (target '%.*s')\n", index,
            (int)gpu_target.target->target_key.size,
            gpu_target.target->target_key.data);
  }

  void SetUpCompute() {
    for (int i = 0; i < 2; ++i) {
      ASSERT_NO_FATAL_FAILURE(SelectDispatchQueue(i));
    }
    for (int i = 0; i < 2; ++i) {
      IREE_ASSERT_OK(iree_hal_semaphore_create(
          devices_[i], IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
          IREE_HAL_SEMAPHORE_FLAG_NONE, &compute_semaphores_[i]));
    }
    for (int i = 0; i < 2; ++i) {
      ASSERT_NO_FATAL_FAILURE(LoadSpin(i));
    }
  }

  // Pool visible to BOTH devices' transfer AND dispatch families, so the same
  // buffer can be a copy endpoint and a dispatch binding.
  iree_status_t CreateComputePool(int device_index, iree_hal_pool_t** out_pool) {
    *out_pool = nullptr;
    iree_hal_pool_family_access_t families[4] = {};
    const iree_hal_queue_family_t* candidates[4] = {
        families_[0], families_[1], dispatch_families_[0],
        dispatch_families_[1]};
    const iree_hal_queue_family_t* seen[4] = {};
    iree_host_size_t count = 0;
    for (int i = 0; i < 4; ++i) {
      if (!candidates[i]) continue;
      bool duplicate = false;
      for (iree_host_size_t j = 0; j < count; ++j) {
        if (seen[j] == candidates[i]) duplicate = true;
      }
      if (duplicate) continue;
      seen[count] = candidates[i];
      families[count].family = candidates[i];
      families[count].usage =
          IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE;
      ++count;
    }
    const iree_hal_pool_scope_t scope = {count, families};
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.placement = PlacementFor(device_index);
    options.trace_name = IREE_SV("peer.compute");
    iree_hal_pool_t* pool = nullptr;
    IREE_RETURN_IF_ERROR(iree_hal_slab_pool_create(
        group_, scope, &options, iree_allocator_system(), &pool));
    pools_.push_back(pool);
    *out_pool = pool;
    return iree_ok_status();
  }

  iree_status_t EnqueueSpin(int index, iree_hal_semaphore_list_t wait,
                            iree_hal_semaphore_list_t signal,
                            iree_hal_buffer_t* scratch, int32_t trips) {
    const auto binding = iree_hal_make_buffer_ref(scratch, 0, kSpinBytes);
    const iree_hal_buffer_ref_list_t bindings = {1, &binding};
    auto config = iree_hal_make_static_dispatch_config(1, 1, 1);
    config.workgroup_size[0] = 64;
    config.workgroup_size[1] = 1;
    config.workgroup_size[2] = 1;
    return iree_hal_queue_dispatch(
        dispatch_queues_[index], wait, signal, executables_[index],
        functions_[index], config,
        iree_make_const_byte_span(&trips, sizeof(trips)), bindings,
        /*barriers=*/nullptr, IREE_HAL_DISPATCH_FLAG_NONE);
  }

  // ---- direct peer-load support (THROWAWAY) ----

  // Push constants for peer_read_i32: word count then arithmetic trip count.
  struct PeerReadConstants {
    int32_t words;
    int32_t trips;
  };

  // The kernel hardcodes its own grid; the host must match it exactly.
  static constexpr uint32_t kPeerReadGroups = 16;
  static constexpr uint32_t kPeerReadWidth = 64;

  void LoadPeerRead(int index) {
    const iree_hal_executable_target_selection_t selection = {
        .family = IREE_SV("amdgpu"),
        .kind_flags = IREE_HAL_EXECUTABLE_TARGET_KIND_FLAG_EXACT,
    };
    const auto gpu_target = iree_hal_device_spec_select_executable_target(
        iree_hal_device_spec(devices_[index]), &selection);
    ASSERT_EQ(gpu_target.outcome,
              IREE_HAL_EXECUTABLE_TARGET_SELECTION_OUTCOME_SELECTED);
    iree_hal_amd_gpu_target_identity_t identity;
    IREE_ASSERT_OK(iree_hal_amd_gpu_target_identity_parse_artifact_key(
        gpu_target.target->target_key, &identity));
    const auto images = iree::hal::cts::CtsRegistry::ListExecutableTargets(
        "amd_cts_peer_read");
    const auto* image = gpu::cts::SelectExecutableTarget(images, identity);
    ASSERT_NE(image, nullptr);
    iree_hal_executable_load_params_t params;
    iree_hal_executable_load_params_initialize(&params);
    params.executable_data = image->data_fn(IREE_SV("peer_read_i32.bin"));
    IREE_ASSERT_OK(iree_hal_executable_load(
        iree_hal_queue_family(dispatch_queues_[index]), gpu_target.target,
        &params, &peer_executables_[index]));
    IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
        peer_executables_[index], IREE_SV("peer_read_i32"),
        &peer_functions_[index]));
    IREE_ASSERT_OK(iree_hal_executable_lookup_function_by_name(
        peer_executables_[index], IREE_SV("peer_read_v4_i32"),
        &peer_v4_functions_[index]));
    fprintf(stderr, "[pl] device %d loaded peer_read_i32 (target '%.*s')\n",
            index, (int)gpu_target.target->target_key.size,
            gpu_target.target->target_key.data);
  }

  iree_hal_dispatch_config_t PeerReadConfig() {
    auto config = iree_hal_make_static_dispatch_config(kPeerReadGroups, 1, 1);
    config.workgroup_size[0] = kPeerReadWidth;
    config.workgroup_size[1] = 1;
    config.workgroup_size[2] = 1;
    return config;
  }

  iree_status_t EnqueuePeerRead(int index, iree_hal_semaphore_list_t wait,
                                iree_hal_semaphore_list_t signal,
                                iree_hal_buffer_t* source,
                                iree_hal_buffer_t* target,
                                iree_device_size_t bytes, int32_t trips) {
    const PeerReadConstants constants = {(int32_t)(bytes / 4), trips};
    const iree_hal_buffer_ref_t refs[2] = {
        iree_hal_make_buffer_ref(source, 0, bytes),
        iree_hal_make_buffer_ref(target, 0, bytes)};
    const iree_hal_buffer_ref_list_t bindings = {2, refs};
    return iree_hal_queue_dispatch(
        dispatch_queues_[index], wait, signal, peer_executables_[index],
        peer_functions_[index], PeerReadConfig(),
        iree_make_const_byte_span(&constants, sizeof(constants)), bindings,
        /*barriers=*/nullptr, IREE_HAL_DISPATCH_FLAG_NONE);
  }

  // Pool over every distinct transfer+dispatch family of both devices, with
  // configurable placement and an optional uncached requirement. |place| < 0
  // selects AUTOMATIC placement.
  iree_status_t CreatePeerPool(int place, bool uncached, const char* trace,
                               iree_hal_pool_t** out_pool) {
    *out_pool = nullptr;
    iree_hal_pool_family_access_t families[4] = {};
    const iree_hal_queue_family_t* candidates[4] = {
        families_[0], families_[1], dispatch_families_[0],
        dispatch_families_[1]};
    const iree_hal_queue_family_t* seen[4] = {};
    iree_host_size_t count = 0;
    for (int i = 0; i < 4; ++i) {
      if (!candidates[i]) continue;
      bool duplicate = false;
      for (iree_host_size_t j = 0; j < count; ++j) {
        if (seen[j] == candidates[i]) duplicate = true;
      }
      if (duplicate) continue;
      seen[count] = candidates[i];
      families[count].family = candidates[i];
      families[count].usage =
          IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE;
      if (uncached) {
        families[count].requirements |= IREE_HAL_POOL_ACCESS_REQUIRE_UNCACHED;
      }
      ++count;
    }
    const iree_hal_pool_scope_t scope = {count, families};
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.placement =
        place < 0 ? iree_hal_pool_placement_t{IREE_HAL_POOL_PLACEMENT_AUTOMATIC,
                                              0}
                  : PlacementFor(place);
    options.trace_name = iree_make_cstring_view(trace);
    iree_hal_pool_t* pool = nullptr;
    IREE_RETURN_IF_ERROR(iree_hal_slab_pool_create(
        group_, scope, &options, iree_allocator_system(), &pool));
    pools_.push_back(pool);
    *out_pool = pool;
    return iree_ok_status();
  }

  iree_hal_executable_t* peer_executables_[2] = {nullptr, nullptr};
  iree_hal_executable_function_t peer_functions_[2] = {
      iree_hal_executable_function_invalid(),
      iree_hal_executable_function_invalid()};
  iree_hal_executable_function_t peer_v4_functions_[2] = {
      iree_hal_executable_function_invalid(),
      iree_hal_executable_function_invalid()};

  iree_hal_queue_family_ordinal_t family_ordinals_[2] = {0, 0};
  uint32_t provisioned_[2] = {0, 0};
  iree_hal_queue_t* dispatch_queues_[2] = {nullptr, nullptr};
  const iree_hal_queue_family_t* dispatch_families_[2] = {nullptr, nullptr};
  iree_hal_executable_t* executables_[2] = {nullptr, nullptr};
  iree_hal_executable_function_t functions_[2] = {
      iree_hal_executable_function_invalid(),
      iree_hal_executable_function_invalid()};
  iree_hal_semaphore_t* compute_semaphores_[2] = {nullptr, nullptr};
  uint64_t compute_counters_[2] = {0, 0};

  iree_async_proactor_pool_t* proactors_ = nullptr;
  iree_async_frontier_tracker_t* tracker_ = nullptr;
  iree_hal_device_t* devices_[2] = {nullptr, nullptr};
  iree_hal_queue_t* queues_[2] = {nullptr, nullptr};
  const iree_hal_queue_family_t* families_[2] = {nullptr, nullptr};
  iree_hal_queue_t* acquired_queues_[2] = {nullptr, nullptr};
  iree_hal_semaphore_t* semaphores_[2] = {nullptr, nullptr};
  uint64_t counters_[2] = {0, 0};
  iree_hal_device_group_t* group_ = nullptr;
  std::vector<iree_hal_pool_t*> pools_;
  std::vector<iree_hal_buffer_t*> buffers_;
};

TEST_F(PeerBandwidthBenchmark, Sweep) {
  iree_hal_pool_t* pool0 = nullptr;
  iree_hal_pool_t* pool1 = nullptr;
  IREE_ASSERT_OK(CreateSharedPool(0, &pool0));
  IREE_ASSERT_OK(CreateSharedPool(1, &pool1));
  // a,c on dev0; b on dev1. a->b is the copy out, b->c the copy back.
  auto* a = Allocate(pool0);
  auto* c = Allocate(pool0);
  auto* b = Allocate(pool1);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  ASSERT_NE(c, nullptr);

  // Correctness gate: the numbers below are only meaningful if the copy is
  // byte-exact, so verify once at a representative size before timing.
  constexpr iree_device_size_t kVerify = 144u * 1024u;
  IREE_ASSERT_OK(Fill(0, a, 0x5A5A1234u, kVerify));
  IREE_ASSERT_OK(Fill(1, b, 0u, kVerify));
  IREE_ASSERT_OK(OneWay(0, a, b, kVerify));
  {
    std::vector<uint32_t> host(kVerify / sizeof(uint32_t), 0xDEADBEEFu);
    IREE_ASSERT_OK(Download(1, b, host.data(), kVerify));
    size_t mismatches = 0;
    for (uint32_t word : host) {
      if (word != 0x5A5A1234u) ++mismatches;
    }
    fprintf(stderr, "[bw] verification readback via dev1: mismatches=%zu\n",
            mismatches);
    ASSERT_EQ(mismatches, 0u);
  }

  // Establish whether a cross-device queue wait is accepted at all; the
  // round-trip column reports which ordering it used.
  bool device_ordered = true;
  {
    iree_status_t probe = RoundTripDeviceOrdered(a, b, c, 4096);
    Report("probe: device-ordered round trip (dev1 waits dev0 semaphore)",
           probe);
    if (!iree_status_is_ok(probe)) {
      iree_status_ignore(probe);
      device_ordered = false;
    }
  }
  fprintf(stderr, "[bw] round-trip ordering = %s\n",
          device_ordered ? "DEVICE (queue waits peer semaphore)"
                         : "HOST (host relays between the two copies)");

  fprintf(stderr,
          "\n[bw] ==== RESULTS (host wall clock, ns; submit+wait) ====\n");
  fprintf(stderr,
          "[bw] %-8s %6s | %12s %10s %10s %8s | %12s %10s %10s %8s | %12s "
          "%10s %10s %8s\n",
          "size", "iters", "0->1 med", "0->1 min", "0->1 max", "GiB/s",
          "1->0 med", "1->0 min", "1->0 max", "GiB/s", "RT med", "RT min",
          "RT max", "GiB/s");

  for (const auto& point : kSizes) {
    std::vector<int64_t> fwd, rev, rt;
    fwd.reserve(point.iters);
    rev.reserve(point.iters);
    rt.reserve(point.iters);

    // Warm up each direction and the round trip before any sample is kept.
    for (int i = 0; i < point.warmup; ++i) {
      IREE_ASSERT_OK(OneWay(0, a, b, point.bytes));
      IREE_ASSERT_OK(OneWay(1, b, c, point.bytes));
      if (device_ordered) {
        IREE_ASSERT_OK(RoundTripDeviceOrdered(a, b, c, point.bytes));
      } else {
        IREE_ASSERT_OK(RoundTripHostOrdered(a, b, c, point.bytes));
      }
    }

    for (int i = 0; i < point.iters; ++i) {
      const iree_time_t t0 = iree_time_now();
      IREE_ASSERT_OK(OneWay(0, a, b, point.bytes));
      const iree_time_t t1 = iree_time_now();
      fwd.push_back((int64_t)(t1 - t0));
    }
    for (int i = 0; i < point.iters; ++i) {
      const iree_time_t t0 = iree_time_now();
      IREE_ASSERT_OK(OneWay(1, b, c, point.bytes));
      const iree_time_t t1 = iree_time_now();
      rev.push_back((int64_t)(t1 - t0));
    }
    for (int i = 0; i < point.iters; ++i) {
      const iree_time_t t0 = iree_time_now();
      if (device_ordered) {
        IREE_ASSERT_OK(RoundTripDeviceOrdered(a, b, c, point.bytes));
      } else {
        IREE_ASSERT_OK(RoundTripHostOrdered(a, b, c, point.bytes));
      }
      const iree_time_t t1 = iree_time_now();
      rt.push_back((int64_t)(t1 - t0));
    }

    const Stats f = Summarize(fwd);
    const Stats r = Summarize(rev);
    const Stats t = Summarize(rt);
    fprintf(stderr,
            "[bw] %-8s %6d | %12.0f %10.0f %10.0f %8.3f | %12.0f %10.0f "
            "%10.0f %8.3f | %12.0f %10.0f %10.0f %8.3f\n",
            point.label, point.iters, f.median_ns, f.min_ns, f.max_ns,
            GiBs(point.bytes, f.median_ns), r.median_ns, r.min_ns, r.max_ns,
            GiBs(point.bytes, r.median_ns), t.median_ns, t.min_ns, t.max_ns,
            GiBs(point.bytes, t.median_ns));
    // Machine-readable row for later analysis.
    fprintf(stderr,
            "[bw-csv] %s,%llu,%d,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,"
            "%.0f,%.0f,%.0f\n",
            point.label, (unsigned long long)point.bytes, point.iters,
            f.median_ns, f.min_ns, f.max_ns, f.p90_ns, r.median_ns, r.min_ns,
            r.max_ns, r.p90_ns, t.median_ns, t.min_ns, t.max_ns, t.p90_ns);
    fflush(stderr);
  }
  fprintf(stderr, "[bw] ==== END RESULTS ====\n");
}


// Decomposes the ~50 us one-way floor seen in Sweep into (a) host-side
// submission cost, (b) completion-observation cost, and (c) actual transfer,
// and asks whether the floor is peer-specific at all by running the identical
// copy entirely within device 0. Also measures batched and chained
// submissions, which model fusing several reduces behind one sync point.
TEST_F(PeerBandwidthBenchmark, Decomposition) {
  iree_hal_pool_t* pool0 = nullptr;
  iree_hal_pool_t* pool1 = nullptr;
  IREE_ASSERT_OK(CreateSharedPool(0, &pool0));
  IREE_ASSERT_OK(CreateSharedPool(1, &pool1));
  auto* a = Allocate(pool0);   // dev0
  auto* c = Allocate(pool0);   // dev0  (local control target)
  auto* b = Allocate(pool1);   // dev1
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  ASSERT_NE(c, nullptr);

  constexpr iree_device_size_t kPoints[] = {
      4u * 1024u, 144u * 1024u, 576u * 1024u, 16u * 1024u * 1024u};
  constexpr const char* kLabels[] = {"4 KiB", "144 KiB", "576 KiB", "16 MiB"};
  constexpr int kIters = 300;
  constexpr int kWarmup = 50;
  constexpr int kBatch = 8;

  fprintf(stderr, "\n[dc] ==== DECOMPOSITION (host wall clock, ns) ====\n");
  fprintf(stderr,
          "[dc] %-9s | %10s %10s | %10s | %12s %12s | %12s %12s\n",
          "size", "submit", "wait", "LOCAL 0->0", "batch8/copy", "batch8 total",
          "chain8/copy", "chain8 total");

  for (size_t p = 0; p < sizeof(kPoints) / sizeof(kPoints[0]); ++p) {
    const iree_device_size_t bytes = kPoints[p];
    std::vector<int64_t> submit_ns, wait_ns, local_ns, batch_ns, chain_ns;

    // --- split submit vs wait on the PEER copy dev0 -> dev1 ---
    for (int i = 0; i < kWarmup; ++i) IREE_ASSERT_OK(OneWay(0, a, b, bytes));
    for (int i = 0; i < kIters; ++i) {
      uint64_t payload = ++counters_[0];
      const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
      const iree_hal_semaphore_list_t signal = {1, &semaphores_[0], &payload};
      const iree_time_t t0 = iree_time_now();
      IREE_ASSERT_OK(iree_hal_queue_copy_linear(queues_[0], none, signal, a, 0,
                                                b, 0, bytes, nullptr,
                                                IREE_HAL_COPY_FLAG_NONE));
      const iree_time_t t1 = iree_time_now();
      IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
          signal, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
      const iree_time_t t2 = iree_time_now();
      submit_ns.push_back((int64_t)(t1 - t0));
      wait_ns.push_back((int64_t)(t2 - t1));
    }

    // --- CONTROL: identical copy, both buffers on device 0 ---
    for (int i = 0; i < kWarmup; ++i) IREE_ASSERT_OK(OneWay(0, a, c, bytes));
    for (int i = 0; i < kIters; ++i) {
      const iree_time_t t0 = iree_time_now();
      IREE_ASSERT_OK(OneWay(0, a, c, bytes));
      const iree_time_t t1 = iree_time_now();
      local_ns.push_back((int64_t)(t1 - t0));
    }

    // --- BATCH: kBatch independent peer copies submitted back to back,
    // one host wait at the end. Marginal cost per copy exposes how much of
    // the floor is per-submission serialization the host pays.
    {
      std::vector<uint64_t> payloads(kBatch);
      for (int rep = 0; rep < kWarmup / 5 + kIters / 10 + 1; ++rep) {
        const bool timed = rep >= kWarmup / 5;
        const iree_time_t t0 = iree_time_now();
        const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
        for (int k = 0; k < kBatch; ++k) {
          payloads[k] = ++counters_[0];
          const iree_hal_semaphore_list_t signal = {1, &semaphores_[0],
                                                    &payloads[k]};
          IREE_ASSERT_OK(iree_hal_queue_copy_linear(
              queues_[0], none, signal, a, 0, b, 0, bytes, nullptr,
              IREE_HAL_COPY_FLAG_NONE));
        }
        const iree_hal_semaphore_list_t last = {1, &semaphores_[0],
                                                &payloads[kBatch - 1]};
        IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
            last, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
        const iree_time_t t1 = iree_time_now();
        if (timed) batch_ns.push_back((int64_t)(t1 - t0));
      }
    }

    // --- CHAIN: kBatch round trips chained device-side (0->1 then 1->0,
    // repeated), one host wait at the end. This is literally "fuse several
    // reduce-shaped exchanges behind a single sync point".
    {
      std::vector<uint64_t> out_p(kBatch), back_p(kBatch);
      for (int rep = 0; rep < kWarmup / 5 + kIters / 10 + 1; ++rep) {
        const bool timed = rep >= kWarmup / 5;
        const iree_time_t t0 = iree_time_now();
        const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
        for (int k = 0; k < kBatch; ++k) {
          out_p[k] = ++counters_[0];
          back_p[k] = ++counters_[1];
          const iree_hal_semaphore_list_t out_signal = {1, &semaphores_[0],
                                                        &out_p[k]};
          const iree_hal_semaphore_list_t back_signal = {1, &semaphores_[1],
                                                         &back_p[k]};
          IREE_ASSERT_OK(iree_hal_queue_copy_linear(
              queues_[0], none, out_signal, a, 0, b, 0, bytes, nullptr,
              IREE_HAL_COPY_FLAG_NONE));
          IREE_ASSERT_OK(iree_hal_queue_copy_linear(
              queues_[1], out_signal, back_signal, b, 0, c, 0, bytes, nullptr,
              IREE_HAL_COPY_FLAG_NONE));
        }
        const iree_hal_semaphore_list_t last = {1, &semaphores_[1],
                                                &back_p[kBatch - 1]};
        IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
            last, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
        const iree_time_t t1 = iree_time_now();
        if (timed) chain_ns.push_back((int64_t)(t1 - t0));
      }
    }

    const Stats s = Summarize(submit_ns);
    const Stats w = Summarize(wait_ns);
    const Stats l = Summarize(local_ns);
    const Stats ba = Summarize(batch_ns);
    const Stats ch = Summarize(chain_ns);
    fprintf(stderr,
            "[dc] %-9s | %10.0f %10.0f | %10.0f | %12.0f %12.0f | %12.0f "
            "%12.0f\n",
            kLabels[p], s.median_ns, w.median_ns, l.median_ns,
            ba.median_ns / kBatch, ba.median_ns, ch.median_ns / kBatch,
            ch.median_ns);
    fprintf(stderr,
            "[dc-csv] %s,%llu,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f\n",
            kLabels[p], (unsigned long long)bytes, s.median_ns, s.min_ns,
            w.median_ns, w.min_ns, l.median_ns, l.min_ns, ba.median_ns,
            ch.median_ns, ch.min_ns);
    fflush(stderr);
  }
  fprintf(stderr, "[dc] ==== END DECOMPOSITION ====\n");
}

// Sustained one-direction 16 MiB traffic, so amdgpu_top can be sampled from
// outside the process to attribute the moving engine to a physical device.
// Duration is fixed by wall clock, not iteration count.
TEST_F(PeerBandwidthBenchmark, SustainedPushDev0ToDev1) {
  iree_hal_pool_t* pool0 = nullptr;
  iree_hal_pool_t* pool1 = nullptr;
  IREE_ASSERT_OK(CreateSharedPool(0, &pool0));
  IREE_ASSERT_OK(CreateSharedPool(1, &pool1));
  auto* a = Allocate(pool0);
  auto* b = Allocate(pool1);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  const iree_device_size_t bytes = kMaxBufferSize;
  const iree_time_t deadline = iree_time_now() + 20000000000ll;  // 20 s
  int64_t copies = 0;
  fprintf(stderr, "[sus] pushing 16 MiB dev0->dev1 on QUEUE0 for 20 s\n");
  fflush(stderr);
  while (iree_time_now() < deadline) {
    IREE_ASSERT_OK(OneWay(0, a, b, bytes));
    ++copies;
  }
  fprintf(stderr, "[sus] completed %lld copies of 16 MiB on queue0\n",
          (long long)copies);
}


// Decomposition showed a single reduce-shaped exchange costs ~112 us while
// EIGHT chained ones cost ~117 us, i.e. the ~50 us unit is the cost of waking
// an idle queue/host on a completion, not PCIe transit. This case scales the
// chain depth so the real question can be read off directly: what do N
// reduce-shaped exchanges cost when they are all submitted as one device-side
// dependency graph with a single host wait at the end? N=48 is one token's
// worth for the 24-layer design; N=24 is the fused variant.
TEST_F(PeerBandwidthBenchmark, ChainDepth) {
  iree_hal_pool_t* pool0 = nullptr;
  iree_hal_pool_t* pool1 = nullptr;
  IREE_ASSERT_OK(CreateSharedPool(0, &pool0));
  IREE_ASSERT_OK(CreateSharedPool(1, &pool1));
  auto* a = Allocate(pool0);
  auto* c = Allocate(pool0);
  auto* b = Allocate(pool1);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  ASSERT_NE(c, nullptr);

  // 4608 B is the exact B=1 all-reduce payload (2304 elements x 2 bytes);
  // 147456 B is B=32 and 589824 B is B=128.
  // 9216 B is the FUSED B=1 payload: two 4608 B reduces combined into one
  // exchange, which is what 48 -> 24 sync points actually costs per exchange.
  constexpr iree_device_size_t kPoints[] = {4608u, 9216u, 147456u, 589824u};
  constexpr const char* kLabels[] = {"4.5 KiB (B=1)", "9 KiB (B=1 FUSED)",
                                     "144 KiB (B=32)", "576 KiB (B=128)"};
  constexpr int kDepths[] = {1, 2, 4, 8, 16, 24, 48, 96};
  constexpr int kIters = 100;
  constexpr int kWarmup = 20;

  fprintf(stderr, "\n[cd] ==== CHAIN DEPTH: N fused reduce-shaped exchanges,"
                  " ONE host wait (host wall clock, ns) ====\n");

  for (size_t p = 0; p < sizeof(kPoints) / sizeof(kPoints[0]); ++p) {
    const iree_device_size_t bytes = kPoints[p];
    fprintf(stderr, "[cd] --- payload %s (%llu B) ---\n", kLabels[p],
            (unsigned long long)bytes);
    fprintf(stderr, "[cd] %6s | %12s %12s %12s | %12s %12s\n", "depth",
            "total med", "total min", "total max", "per-xchg", "marginal");
    double depth1_median = 0.0;
    for (int di = 0; di < (int)(sizeof(kDepths) / sizeof(kDepths[0])); ++di) {
      const int depth = kDepths[di];
      std::vector<uint64_t> out_p(depth), back_p(depth);
      std::vector<int64_t> samples;
      for (int rep = 0; rep < kWarmup + kIters; ++rep) {
        const iree_time_t t0 = iree_time_now();
        const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
        for (int k = 0; k < depth; ++k) {
          out_p[k] = ++counters_[0];
          back_p[k] = ++counters_[1];
          const iree_hal_semaphore_list_t out_signal = {1, &semaphores_[0],
                                                        &out_p[k]};
          const iree_hal_semaphore_list_t back_signal = {1, &semaphores_[1],
                                                         &back_p[k]};
          IREE_ASSERT_OK(iree_hal_queue_copy_linear(
              queues_[0], none, out_signal, a, 0, b, 0, bytes, nullptr,
              IREE_HAL_COPY_FLAG_NONE));
          IREE_ASSERT_OK(iree_hal_queue_copy_linear(
              queues_[1], out_signal, back_signal, b, 0, c, 0, bytes, nullptr,
              IREE_HAL_COPY_FLAG_NONE));
        }
        const iree_hal_semaphore_list_t last = {1, &semaphores_[1],
                                                &back_p[depth - 1]};
        IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
            last, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
        const iree_time_t t1 = iree_time_now();
        if (rep >= kWarmup) samples.push_back((int64_t)(t1 - t0));
      }
      const Stats s = Summarize(samples);
      if (depth == 1) depth1_median = s.median_ns;
      const double marginal =
          depth > 1 ? (s.median_ns - depth1_median) / (double)(depth - 1) : 0.0;
      fprintf(stderr, "[cd] %6d | %12.0f %12.0f %12.0f | %12.0f %12.0f\n",
              depth, s.median_ns, s.min_ns, s.max_ns,
              s.median_ns / (double)depth, marginal);
      fprintf(stderr, "[cd-csv] %llu,%d,%.0f,%.0f,%.0f\n",
              (unsigned long long)bytes, depth, s.median_ns, s.min_ns,
              s.max_ns);
      fflush(stderr);
    }
  }
  fprintf(stderr, "[cd] ==== END CHAIN DEPTH ====\n");
}


// ===========================================================================
// THE QUESTION: the cheap ~6 us amortized chained reduce was measured with
// NOTHING between the exchanges, so the queues never drained mid-chain. In
// the real decoder each reduce follows a kernel that just finished and gates
// the next layer. This case puts a GENUINE dispatch between consecutive
// exchanges and compares:
//   A) copies only, one host wait            (re-anchors the known baseline)
//   B) dispatch + exchange, one host wait    (the design's intended shape)
//   C) dispatch + exchange, host wait each   (the disaster case)
// All in ONE process so thermal/clock state is shared and the three are
// directly comparable.
// ===========================================================================
TEST_F(PeerBandwidthBenchmark, ComputeInterleaved) {
  ASSERT_NO_FATAL_FAILURE(SetUpCompute());

  iree_hal_pool_t* pool0 = nullptr;
  iree_hal_pool_t* pool1 = nullptr;
  IREE_ASSERT_OK(CreateComputePool(0, &pool0));
  IREE_ASSERT_OK(CreateComputePool(1, &pool1));
  auto* a = Allocate(pool0);
  auto* c = Allocate(pool0);
  auto* scratch0 = Allocate(pool0);
  auto* b = Allocate(pool1);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  ASSERT_NE(c, nullptr);
  ASSERT_NE(scratch0, nullptr);

  constexpr iree_device_size_t kBytes = 4608u;  // B=1 reduce payload.

  // ---- step 1: is a standalone dispatch even working, and how long is it? ----
  fprintf(stderr, "\n[ci] ==== dispatch calibration (single dispatch, host "
                  "wait; host wall clock ns) ====\n");
  constexpr int32_t kTripPoints[] = {1, 16, 64, 256, 1024};
  fprintf(stderr, "[ci] %8s | %12s %12s %12s\n", "trips", "median", "min",
          "max");
  for (int32_t trips : kTripPoints) {
    std::vector<int64_t> samples;
    bool ok = true;
    for (int rep = 0; rep < 220 && ok; ++rep) {
      const iree_time_t t0 = iree_time_now();
      uint64_t payload = ++compute_counters_[0];
      const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
      const iree_hal_semaphore_list_t signal = {1, &compute_semaphores_[0],
                                                &payload};
      iree_status_t st = EnqueueSpin(0, none, signal, scratch0, trips);
      if (!iree_status_is_ok(st)) {
        Report("dispatch enqueue", st);
        iree_status_ignore(st);
        ok = false;
        break;
      }
      st = iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                        IREE_ASYNC_WAIT_FLAG_NONE);
      if (!iree_status_is_ok(st)) {
        Report("dispatch wait", st);
        iree_status_ignore(st);
        ok = false;
        break;
      }
      const iree_time_t t1 = iree_time_now();
      if (rep >= 20) samples.push_back((int64_t)(t1 - t0));
    }
    if (!ok) {
      fprintf(stderr, "[ci] %8d | FAILED\n", trips);
      continue;
    }
    const Stats s = Summarize(samples);
    fprintf(stderr, "[ci] %8d | %12.0f %12.0f %12.0f\n", trips, s.median_ns,
            s.min_ns, s.max_ns);
    fprintf(stderr, "[ci-cal] %d,%.0f,%.0f,%.0f\n", trips, s.median_ns,
            s.min_ns, s.max_ns);
    fflush(stderr);
  }

  // ---- step 2: the three variants ----
  // Kernel trip counts: "short" is a few microseconds of real work, "long" is
  // tuned by the calibration above to tens of microseconds so the queue has
  // genuinely drained before the following exchange becomes eligible.
  struct Variant {
    const char* label;
    bool dispatch;        // place a spin dispatch before each exchange
    bool host_sync;       // host wait after every exchange
    bool back_edge;       // exchange k+1 device-waits on exchange k's result
    int32_t trips;        // kernel trip count (ignored when !dispatch)
  };
  const Variant kVariants[] = {
      // A: the PRIOR measurement's shape -- 48 exchanges fanned out with no
      // dependency from exchange k back into exchange k+1.
      {"A  copies, no back-edge, 1 wait", false, false, false, 0},
      // A2: the SAME copies, but exchange k+1 device-waits on exchange k.
      // This is the serial dependency the decoder actually has.
      {"A2 copies, BACK-EDGE, 1 wait", false, false, true, 0},
      // B: the design's intended shape -- dispatch between exchanges, real
      // serial dependency, one host wait.
      {"B  disp+xchg, BACK-EDGE, 1 wait, t=1", true, false, true, 1},
      {"B  disp+xchg, BACK-EDGE, 1 wait, t=64", true, false, true, 64},
      {"B  disp+xchg, BACK-EDGE, 1 wait, t=1024", true, false, true, 1024},
      // B2: same dispatches, back-edge REMOVED, to attribute the cost.
      {"B2 disp+xchg, no back-edge, 1 wait, t=1", true, false, false, 1},
      {"B2 disp+xchg, no back-edge, 1 wait, t=64", true, false, false, 64},
      // C: the disaster case -- host wait after every exchange.
      {"C  disp+xchg, host sync, t=1", true, true, false, 1},
      {"C  disp+xchg, host sync, t=64", true, true, false, 64},
      {"C  disp+xchg, host sync, t=1024", true, true, false, 1024},
      // C2: copies only, host wait after every exchange (the standalone
      // ~110 us figure, 48 times).
      {"C2 copies only, host sync", false, true, false, 0},
      // D: dispatch only, chained, one wait (control).
      {"D  dispatch only, 1 wait, t=1", true, false, true, -1},
      {"D  dispatch only, 1 wait, t=64", true, false, true, -64},
  };
  constexpr int kDepths[] = {24, 48};
  constexpr int kIters = 120;
  constexpr int kWarmup = 20;

  fprintf(stderr,
          "\n[ci] ==== INTERLEAVED CHAINS, payload %llu B (host wall clock, "
          "ns) ====\n",
          (unsigned long long)kBytes);
  fprintf(stderr, "[ci] %-40s %6s | %12s %12s %12s %12s | %10s\n", "variant",
          "depth", "total med", "total min", "total max", "total p90",
          "per-xchg");

  for (const Variant& v : kVariants) {
    const bool dispatch_only = v.trips < 0;
    const int32_t trips = dispatch_only ? -v.trips : v.trips;
    for (int depth : kDepths) {
      std::vector<uint64_t> comp_p(depth), out_p(depth), back_p(depth);
      std::vector<int64_t> samples;
      iree_status_t failure = iree_ok_status();
      for (int rep = 0; rep < kWarmup + kIters; ++rep) {
        const iree_time_t t0 = iree_time_now();
        const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
        for (int k = 0; k < depth && iree_status_is_ok(failure); ++k) {
          // The dispatch depends on the PREVIOUS exchange, device-side.
          const iree_hal_semaphore_list_t prev_back = {
              1, &semaphores_[1], &back_p[k - 1 < 0 ? 0 : k - 1]};
          (void)prev_back;
          comp_p[k] = ++compute_counters_[0];
          out_p[k] = ++counters_[0];
          back_p[k] = ++counters_[1];
          const iree_hal_semaphore_list_t comp_signal = {
              1, &compute_semaphores_[0], &comp_p[k]};
          const iree_hal_semaphore_list_t out_signal = {1, &semaphores_[0],
                                                        &out_p[k]};
          const iree_hal_semaphore_list_t back_signal = {1, &semaphores_[1],
                                                         &back_p[k]};
          // k==0 has nothing to wait on; with host_sync the host has already
          // relayed the ordering, so no device back-edge is needed.
          const bool chain_back = v.back_edge && (k > 0) && !v.host_sync;
          if (v.dispatch) {
            failure = EnqueueSpin(0, chain_back ? prev_back : none,
                                  comp_signal, scratch0, trips);
            if (!iree_status_is_ok(failure)) break;
          }
          if (!dispatch_only) {
            failure = iree_hal_queue_copy_linear(
                queues_[0],
                v.dispatch ? comp_signal : (chain_back ? prev_back : none),
                out_signal, a, 0, b, 0, kBytes, nullptr,
                IREE_HAL_COPY_FLAG_NONE);
            if (!iree_status_is_ok(failure)) break;
            failure = iree_hal_queue_copy_linear(
                queues_[1], out_signal, back_signal, b, 0, c, 0, kBytes,
                nullptr, IREE_HAL_COPY_FLAG_NONE);
            if (!iree_status_is_ok(failure)) break;
          }
          if (v.host_sync) {
            const iree_hal_semaphore_list_t stop =
                dispatch_only ? comp_signal : back_signal;
            failure = iree_hal_semaphore_list_wait(
                stop, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE);
            if (!iree_status_is_ok(failure)) break;
          }
        }
        if (!iree_status_is_ok(failure)) break;
        if (!v.host_sync) {
          const iree_hal_semaphore_list_t last =
              dispatch_only
                  ? iree_hal_semaphore_list_t{1, &compute_semaphores_[0],
                                              &comp_p[depth - 1]}
                  : iree_hal_semaphore_list_t{1, &semaphores_[1],
                                              &back_p[depth - 1]};
          failure = iree_hal_semaphore_list_wait(last, iree_infinite_timeout(),
                                                 IREE_ASYNC_WAIT_FLAG_NONE);
          if (!iree_status_is_ok(failure)) break;
        }
        const iree_time_t t1 = iree_time_now();
        if (rep >= kWarmup) samples.push_back((int64_t)(t1 - t0));
      }
      if (!iree_status_is_ok(failure)) {
        Report(v.label, failure);
        iree_status_ignore(failure);
        fprintf(stderr, "[ci] %-40s %6d | NOT EXPRESSIBLE / FAILED\n", v.label,
                depth);
        fflush(stderr);
        continue;
      }
      const Stats s = Summarize(samples);
      fprintf(stderr, "[ci] %-40s %6d | %12.0f %12.0f %12.0f %12.0f | %10.0f\n",
              v.label, depth, s.median_ns, s.min_ns, s.max_ns, s.p90_ns,
              s.median_ns / (double)depth);
      fprintf(stderr, "[ci-csv] %s,%d,%d,%.0f,%.0f,%.0f,%.0f,%d\n", v.label,
              depth, s.n, s.median_ns, s.min_ns, s.max_ns, s.p90_ns, s.n);
      fflush(stderr);
    }
  }
  fprintf(stderr, "[ci] ==== END INTERLEAVED CHAINS ====\n");
}


// ===========================================================================
// DECISIVE CONTROL (THROWAWAY): do DISPATCHES chain at all?
//
// The interleaved case showed ~130 us per exchange once a dispatch sits in
// the chain, versus ~7 us for copies alone -- but that number cannot say
// whether the cost belongs to the dispatch itself, to the dispatch->copy
// handoff, or to the semaphore signalling between them. This case removes the
// copies entirely and sweeps the chain depth over three signalling shapes:
//   1. every dispatch signals, and the next explicitly waits on it
//   2. every dispatch signals, nothing waits (in-order queue supplies order)
//   3. only the LAST dispatch signals
// The marginal cost of an extra dispatch under each shape localizes the cost.
// ===========================================================================
TEST_F(PeerBandwidthBenchmark, DispatchChain) {
  ASSERT_NO_FATAL_FAILURE(SetUpCompute());
  iree_hal_pool_t* pool0 = nullptr;
  IREE_ASSERT_OK(CreateComputePool(0, &pool0));
  auto* scratch0 = Allocate(pool0);
  ASSERT_NE(scratch0, nullptr);

  enum Shape { kSignalAllWaitPrev, kSignalAllNoWait, kSignalLastOnly };
  struct Case {
    const char* label;
    Shape shape;
    int32_t trips;
  };
  const Case kCases[] = {
      {"1 signal-each+wait-prev trips=1", kSignalAllWaitPrev, 1},
      {"2 signal-each, no wait   trips=1", kSignalAllNoWait, 1},
      {"3 signal-last only       trips=1", kSignalLastOnly, 1},
      {"1 signal-each+wait-prev trips=64", kSignalAllWaitPrev, 64},
      {"2 signal-each, no wait   trips=64", kSignalAllNoWait, 64},
      {"3 signal-last only       trips=64", kSignalLastOnly, 64},
  };
  constexpr int kDepths[] = {1, 2, 4, 8, 16, 24, 48};
  constexpr int kIters = 150;
  constexpr int kWarmup = 20;

  fprintf(stderr, "\n[dc] ==== DISPATCH CHAIN DEPTH (host wall clock, ns) ====\n");
  for (const Case& cs : kCases) {
    fprintf(stderr, "[dc] --- %s ---\n", cs.label);
    fprintf(stderr, "[dc] %6s | %12s %12s %12s %12s | %10s %10s\n", "depth",
            "total med", "total min", "total max", "total p90", "per-disp",
            "marginal");
    double depth1_median = 0.0;
    for (int depth : kDepths) {
      std::vector<uint64_t> payloads(depth);
      std::vector<int64_t> samples;
      iree_status_t failure = iree_ok_status();
      for (int rep = 0; rep < kWarmup + kIters; ++rep) {
        const iree_time_t t0 = iree_time_now();
        const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
        for (int k = 0; k < depth; ++k) {
          payloads[k] = ++compute_counters_[0];
          const bool signal_here =
              cs.shape != kSignalLastOnly || k == depth - 1;
          const iree_hal_semaphore_list_t signal = {
              1, &compute_semaphores_[0], &payloads[k]};
          const iree_hal_semaphore_list_t prev = {
              1, &compute_semaphores_[0], &payloads[k - 1 < 0 ? 0 : k - 1]};
          const bool wait_here = cs.shape == kSignalAllWaitPrev && k > 0;
          failure = EnqueueSpin(0, wait_here ? prev : none,
                                signal_here ? signal : none, scratch0,
                                cs.trips);
          if (!iree_status_is_ok(failure)) break;
        }
        if (!iree_status_is_ok(failure)) break;
        const iree_hal_semaphore_list_t last = {1, &compute_semaphores_[0],
                                                &payloads[depth - 1]};
        failure = iree_hal_semaphore_list_wait(last, iree_infinite_timeout(),
                                               IREE_ASYNC_WAIT_FLAG_NONE);
        if (!iree_status_is_ok(failure)) break;
        const iree_time_t t1 = iree_time_now();
        if (rep >= kWarmup) samples.push_back((int64_t)(t1 - t0));
      }
      if (!iree_status_is_ok(failure)) {
        Report(cs.label, failure);
        iree_status_ignore(failure);
        fprintf(stderr, "[dc] %6d | FAILED\n", depth);
        fflush(stderr);
        continue;
      }
      const Stats s = Summarize(samples);
      if (depth == 1) depth1_median = s.median_ns;
      const double marginal =
          depth > 1 ? (s.median_ns - depth1_median) / (double)(depth - 1) : 0.0;
      fprintf(stderr,
              "[dc] %6d | %12.0f %12.0f %12.0f %12.0f | %10.0f %10.0f\n", depth,
              s.median_ns, s.min_ns, s.max_ns, s.p90_ns,
              s.median_ns / (double)depth, marginal);
      fprintf(stderr, "[dc-csv] %s,%d,%d,%.0f,%.0f,%.0f,%.0f\n", cs.label,
              depth, s.n, s.median_ns, s.min_ns, s.max_ns, s.p90_ns);
      fflush(stderr);
    }
  }
  fprintf(stderr, "[dc] ==== END DISPATCH CHAIN DEPTH ====\n");
}


// ===========================================================================
// ATTRIBUTION (THROWAWAY): the interleaved case showed that a device-side
// BACK-EDGE -- exchange k+1 waiting on exchange k's far-side completion --
// costs ~130 us per exchange, while the same 48 exchanges without that edge
// cost ~9 us each. Is that cost specific to the PCIe peer link, or is it the
// generic cost of one queue observing another queue's semaphore? This case
// runs the identical chain shape with both hops on ONE device (two queues of
// the same family) and compares against the cross-device chain.
// ===========================================================================
TEST_F(PeerBandwidthBenchmark, BackEdgeAttribution) {
  // Second queue on device 0's transfer/dispatch family, plus its own
  // semaphore, so a same-device two-queue chain has the same shape.
  const auto* spec = iree_hal_device_spec_queues(iree_hal_device_spec(devices_[0]));
  iree_hal_queue_t* alt_queue = nullptr;
  for (iree_host_size_t i = 0; i < spec->family_count; ++i) {
    if (iree_hal_device_queue_family(devices_[0], i) != families_[0]) continue;
    if (spec->families[i].provisioned_queue_count < 2) break;
    alt_queue = iree_hal_device_queue(devices_[0],
                                      (iree_hal_queue_family_ordinal_t)i, 1);
    break;
  }
  if (!alt_queue) GTEST_SKIP() << "device 0 family has no second queue";
  iree_hal_semaphore_t* alt_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      devices_[0], IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_NONE, &alt_semaphore));
  uint64_t alt_counter = 0;

  iree_hal_pool_t* pool0 = nullptr;
  iree_hal_pool_t* pool1 = nullptr;
  IREE_ASSERT_OK(CreateSharedPool(0, &pool0));
  IREE_ASSERT_OK(CreateSharedPool(1, &pool1));
  auto* a = Allocate(pool0);
  auto* c = Allocate(pool0);
  auto* local_mid = Allocate(pool0);
  auto* b = Allocate(pool1);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  ASSERT_NE(c, nullptr);
  ASSERT_NE(local_mid, nullptr);

  constexpr iree_device_size_t kBytes = 4608u;
  constexpr int kDepths[] = {1, 8, 24, 48};
  constexpr int kIters = 120;
  constexpr int kWarmup = 20;

  struct Case {
    const char* label;
    bool peer;        // second hop on device 1 (PCIe) vs device 0 (local)
    bool back_edge;   // exchange k+1 waits on exchange k's far-side signal
  };
  const Case kCases[] = {
      {"peer  hop, no back-edge", true, false},
      {"peer  hop, BACK-EDGE", true, true},
      {"local hop, no back-edge", false, false},
      {"local hop, BACK-EDGE", false, true},
  };

  fprintf(stderr, "\n[be] ==== BACK-EDGE ATTRIBUTION, payload %llu B "
                  "(host wall clock, ns) ====\n", (unsigned long long)kBytes);
  for (const Case& cs : kCases) {
    fprintf(stderr, "[be] --- %s ---\n", cs.label);
    fprintf(stderr, "[be] %6s | %12s %12s %12s %12s | %10s\n", "depth",
            "total med", "total min", "total max", "total p90", "per-xchg");
    for (int depth : kDepths) {
      std::vector<uint64_t> out_p(depth), back_p(depth);
      std::vector<int64_t> samples;
      iree_status_t failure = iree_ok_status();
      // The far-side semaphore and queue differ between the two topologies.
      iree_hal_semaphore_t** far_sem =
          cs.peer ? &semaphores_[1] : &alt_semaphore;
      iree_hal_queue_t* far_queue = cs.peer ? queues_[1] : alt_queue;
      iree_hal_buffer_t* mid = cs.peer ? b : local_mid;
      for (int rep = 0; rep < kWarmup + kIters; ++rep) {
        const iree_time_t t0 = iree_time_now();
        const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
        for (int k = 0; k < depth; ++k) {
          out_p[k] = ++counters_[0];
          back_p[k] = cs.peer ? ++counters_[1] : ++alt_counter;
          const iree_hal_semaphore_list_t out_signal = {1, &semaphores_[0],
                                                        &out_p[k]};
          const iree_hal_semaphore_list_t back_signal = {1, far_sem,
                                                         &back_p[k]};
          const iree_hal_semaphore_list_t prev_back = {
              1, far_sem, &back_p[k - 1 < 0 ? 0 : k - 1]};
          const bool chain_back = cs.back_edge && k > 0;
          failure = iree_hal_queue_copy_linear(
              queues_[0], chain_back ? prev_back : none, out_signal, a, 0, mid,
              0, kBytes, nullptr, IREE_HAL_COPY_FLAG_NONE);
          if (!iree_status_is_ok(failure)) break;
          failure = iree_hal_queue_copy_linear(
              far_queue, out_signal, back_signal, mid, 0, c, 0, kBytes, nullptr,
              IREE_HAL_COPY_FLAG_NONE);
          if (!iree_status_is_ok(failure)) break;
        }
        if (!iree_status_is_ok(failure)) break;
        const iree_hal_semaphore_list_t last = {1, far_sem, &back_p[depth - 1]};
        failure = iree_hal_semaphore_list_wait(last, iree_infinite_timeout(),
                                               IREE_ASYNC_WAIT_FLAG_NONE);
        if (!iree_status_is_ok(failure)) break;
        const iree_time_t t1 = iree_time_now();
        if (rep >= kWarmup) samples.push_back((int64_t)(t1 - t0));
      }
      if (!iree_status_is_ok(failure)) {
        Report(cs.label, failure);
        iree_status_ignore(failure);
        fprintf(stderr, "[be] %6d | FAILED / NOT EXPRESSIBLE\n", depth);
        fflush(stderr);
        continue;
      }
      const Stats s = Summarize(samples);
      fprintf(stderr, "[be] %6d | %12.0f %12.0f %12.0f %12.0f | %10.0f\n",
              depth, s.median_ns, s.min_ns, s.max_ns, s.p90_ns,
              s.median_ns / (double)depth);
      fprintf(stderr, "[be-csv] %s,%d,%d,%.0f,%.0f,%.0f,%.0f\n", cs.label,
              depth, s.n, s.median_ns, s.min_ns, s.max_ns, s.p90_ns);
      fflush(stderr);
    }
  }
  iree_hal_semaphore_release(alt_semaphore);
  fprintf(stderr, "[be] ==== END BACK-EDGE ATTRIBUTION ====\n");
}

// ===========================================================================
// ATOMIC POOL MATRIX (THROWAWAY)
//
// The queue families advertise full atomic capability (ops 0x7f in all four
// width/scope cells). Pool creation for a two-family atomics scope still
// fails UNAVAILABLE. This sweep isolates WHICH part of the request the
// native memory route refuses: the placement, the local site's atomics, or
// the REMOTE (peer) site's atomics.
// ===========================================================================

// Prints just the code and first clause, without the stack trace.
void ReportShort(const char* what, iree_status_t status) {
  if (iree_status_is_ok(status)) {
    fprintf(stderr, "[mx] %-58s OK\n", what);
    return;
  }
  char* buffer = nullptr;
  iree_host_size_t length = 0;
  const iree_allocator_t allocator = iree_allocator_system();
  std::string message;
  if (iree_status_to_string(status, &allocator, &buffer, &length)) {
    message.assign(buffer, length);
    iree_allocator_free(allocator, buffer);
  }
  const size_t cut = message.find("; stack:");
  if (cut != std::string::npos) message.resize(cut);
  const size_t nl = message.find('\n');
  if (nl != std::string::npos) message.resize(nl);
  // Drop the long file:line prefix.
  const size_t sep = message.rfind(".c:");
  if (sep != std::string::npos) {
    const size_t colon = message.find(' ', sep);
    if (colon != std::string::npos) message = message.substr(colon + 1);
  }
  fprintf(stderr, "[mx] %-58s %s\n", what, message.c_str());
}

TEST_F(PeerBandwidthBenchmark, AtomicPoolMatrix) {
  const iree_hal_atomic_operation_flags_t kWaitStore =
      IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
      IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;

  struct Cell {
    const char* label;
    int family_count;       // 1 = dev0 only, 2 = both
    int place;              // -1 = AUTOMATIC, else device index
    bool atomics_on[2];     // require atomics from dev0 / dev1 family
    iree_hal_atomic_operation_flags_t ops;
    bool wide;              // 64-bit instead of 32-bit
    bool system_scope;
    bool zero_compute;
    bool host_access;       // also request a public host mapping
    bool host_atomics;
  };
  const Cell kCells[] = {
      // --- baselines ---
      {"1 fam(dev0), place dev0, NO atomics", 1, 0, {false, false}, 0, false, false, false, false, false},
      {"2 fam, place dev0, NO atomics", 2, 0, {false, false}, 0, false, false, false, false, false},
      // --- local atomics ---
      {"1 fam(dev0), place dev0, atomics dev0 d32 W|S", 1, 0, {true, false}, kWaitStore, false, false, false, false, false},
      {"1 fam(dev0), place AUTO, atomics dev0 d32 W|S", 1, -1, {true, false}, kWaitStore, false, false, false, false, false},
      {"1 fam(dev0), place dev0, atomics dev0 d32 WAIT", 1, 0, {true, false}, IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT, false, false, false, false, false},
      {"1 fam(dev0), place dev0, atomics dev0 d32 STORE", 1, 0, {true, false}, IREE_HAL_ATOMIC_OPERATION_FLAG_STORE, false, false, false, false, false},
      {"1 fam(dev0), place dev0, atomics dev0 d64 W|S", 1, 0, {true, false}, kWaitStore, true, false, false, false, false},
      {"1 fam(dev0), place dev0, atomics dev0 s32 W|S", 1, 0, {true, false}, kWaitStore, false, true, false, false, false},
      {"1 fam(dev0), place dev0, atomics dev0 d32 W|S +ZC", 1, 0, {true, false}, kWaitStore, false, false, true, false, false},
      // --- the decisive peer cells ---
      {"2 fam, place dev0, atomics dev0 ONLY (local site)", 2, 0, {true, false}, kWaitStore, false, false, false, false, false},
      {"2 fam, place dev0, atomics dev1 ONLY (PEER site)", 2, 0, {false, true}, kWaitStore, false, false, false, false, false},
      {"2 fam, place dev0, atomics BOTH d32 W|S", 2, 0, {true, true}, kWaitStore, false, false, false, false, false},
      {"2 fam, place AUTO, atomics BOTH d32 W|S", 2, -1, {true, true}, kWaitStore, false, false, false, false, false},
      {"2 fam, place dev0, atomics dev1 ONLY WAIT", 2, 0, {false, true}, IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT, false, false, false, false, false},
      {"2 fam, place dev0, atomics dev1 ONLY STORE", 2, 0, {false, true}, IREE_HAL_ATOMIC_OPERATION_FLAG_STORE, false, false, false, false, false},
      {"2 fam, place AUTO, atomics dev1 ONLY W|S", 2, -1, {false, true}, kWaitStore, false, false, false, false, false},
      // --- host / system-memory flag route (the vLLM peer-mapped shape) ---
      {"2 fam +host map, place AUTO, atomics BOTH d32 W|S", 2, -1, {true, true}, kWaitStore, false, false, false, true, false},
      {"2 fam +host map, place AUTO, atomics BOTH s32 W|S", 2, -1, {true, true}, kWaitStore, false, true, false, true, false},
      {"2 fam +host map+hostatomics, AUTO, BOTH s32 W|S", 2, -1, {true, true}, kWaitStore, false, true, false, true, true},
      {"1 fam +host map, place AUTO, atomics dev0 s32 W|S", 1, -1, {true, false}, kWaitStore, false, true, false, true, false},
  };

  fprintf(stderr, "\n[mx] ==== ATOMIC POOL MATRIX ====\n");
  for (const Cell& c : kCells) {
    iree_hal_atomic_operation_capabilities_t need = {};
    if (c.ops) {
      if (c.system_scope) {
        if (c.wide) {
          need.system_scope_64 = c.ops;
        } else {
          need.system_scope_32 = c.ops;
        }
      } else {
        if (c.wide) {
          need.device_scope_64 = c.ops;
        } else {
          need.device_scope_32 = c.ops;
        }
      }
    }
    iree_hal_pool_family_access_t fam[2] = {};
    for (int i = 0; i < c.family_count; ++i) {
      fam[i].family = families_[i];
      fam[i].usage =
          IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE;
      if (c.atomics_on[i]) {
        fam[i].atomics.queue = need;
        if (c.zero_compute) fam[i].atomics.queue_zero_compute = need;
      }
    }
    iree_hal_pool_scope_t scope = {};
    scope.family_count = (iree_host_size_t)c.family_count;
    scope.families = fam;
    if (c.host_access) {
      scope.host.access = IREE_HAL_MEMORY_ACCESS_ALL;
      scope.host.modes = IREE_HAL_MAPPING_MODE_SCOPED;
      if (c.host_atomics) scope.host.atomics = need;
    }
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.placement = c.place < 0
                            ? iree_hal_pool_placement_t{
                                  IREE_HAL_POOL_PLACEMENT_AUTOMATIC, 0}
                            : PlacementFor(c.place);
    options.trace_name = IREE_SV("peer.matrix");
    iree_hal_pool_t* pool = nullptr;
    iree_status_t status = iree_hal_slab_pool_create(
        group_, scope, &options, iree_allocator_system(), &pool);
    ReportShort(c.label, status);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      continue;
    }
    pools_.push_back(pool);
    // What does the created pool actually promise at each device's site?
    for (int s = 0; s < 2; ++s) {
      const iree_hal_memory_site_t site = {IREE_HAL_MEMORY_SITE_QUEUE,
                                           families_[s]};
      iree_hal_memory_scope_t mscope = {};
      IREE_ASSERT_OK(
          iree_hal_device_group_resolve_memory_scope(group_, site, &mscope));
      const auto q = iree_hal_pool_query_atomic_operations(pool, mscope);
      const auto z =
          iree_hal_pool_query_zero_compute_atomic_operations(pool, mscope);
      fprintf(stderr,
              "[mx]     at dev%d site: queue d32=0x%02x d64=0x%02x "
              "s32=0x%02x s64=0x%02x | zc d32=0x%02x s32=0x%02x\n",
              s, q.device_scope_32, q.device_scope_64, q.system_scope_32,
              q.system_scope_64, z.device_scope_32, z.system_scope_32);
    }
  }
  fprintf(stderr, "[mx] ==== END ATOMIC POOL MATRIX ====\n");
}

// ===========================================================================
// ATOMIC-WAIT BACK-EDGE MEASUREMENT (THROWAWAY)
//
// Replaces the cross-device SEMAPHORE edge of the BackEdgeAttribution chain
// with a device-side spin on a peer-visible flag (iree_hal_queue_atomic_wait
// + iree_hal_queue_atomic_store), and measures both in the same process.
//
// Memory facts established by AtomicPoolMatrix on this box:
//   * both GPU queue families advertise ops 0x7f in all four width/scope
//     cells, so the QUEUE side can do everything;
//   * a PLACEMENT_REQUIRED (device-local VRAM) buffer canNOT be atomically
//     accessed by the peer GPU -- that pool scope is UNAVAILABLE;
//   * a two-family AUTOMATIC-placement pool CAN, and reports 0x7f at both
//     devices' sites in both the device and system coherence domains.
// So the payload stays in VRAM and the FLAGS live in the automatic
// (system-coherent) pool. That is the vLLM peer-mapped-flag shape.
// ===========================================================================

double LoadAverage() {
  FILE* f = fopen("/proc/loadavg", "r");
  if (!f) return -1.0;
  double one = -1.0;
  if (fscanf(f, "%lf", &one) != 1) one = -1.0;
  fclose(f);
  return one;
}

TEST_F(PeerBandwidthBenchmark, AtomicWaitBackEdge) {
  constexpr iree_device_size_t kBytes = 4608u;
  // One flag per 4 KiB page: uncached / peer-mapped storage is page-granular
  // and distinct pages keep the four flags off each other's lines.
  constexpr iree_device_size_t kFlagStride = 4096u;
  constexpr iree_device_size_t kFlagBufferSize = 64u * 1024u;
  constexpr iree_device_size_t kFwdOff = 0u;
  constexpr iree_device_size_t kBackOff = kFlagStride;
  constexpr iree_device_size_t kLocalFwdOff = 2u * kFlagStride;
  constexpr iree_device_size_t kLocalBackOff = 3u * kFlagStride;

  const iree_hal_atomic_operation_flags_t kWaitStore =
      IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
      IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;

  // ---- queues ----
  const auto* spec0 =
      iree_hal_device_spec_queues(iree_hal_device_spec(devices_[0]));
  const auto* spec1 =
      iree_hal_device_spec_queues(iree_hal_device_spec(devices_[1]));
  ASSERT_GE(spec0->families[0].provisioned_queue_count, 4u);
  ASSERT_GE(spec1->families[0].provisioned_queue_count, 2u);
  // dev0: 0 producer copies, 1 back-edge waiter, 2 local second hop,
  //       3 local forward waiter.  dev1: 0 consumer copies, 1 fwd waiter.
  iree_hal_queue_t* q0 = queues_[0];
  iree_hal_queue_t* qw0 = iree_hal_device_queue(devices_[0], 0, 1);
  iree_hal_queue_t* q0b = iree_hal_device_queue(devices_[0], 0, 2);
  iree_hal_queue_t* qw0b = iree_hal_device_queue(devices_[0], 0, 3);
  iree_hal_queue_t* q1 = queues_[1];
  iree_hal_queue_t* qw1 = iree_hal_device_queue(devices_[1], 0, 1);
  ASSERT_NE(qw0, nullptr);
  ASSERT_NE(q0b, nullptr);
  ASSERT_NE(qw0b, nullptr);
  ASSERT_NE(qw1, nullptr);

  // ---- payload pools (VRAM, placement REQUIRED; existing recipe) ----
  iree_hal_pool_t* pool0 = nullptr;
  iree_hal_pool_t* pool1 = nullptr;
  IREE_ASSERT_OK(CreateSharedPool(0, &pool0));
  IREE_ASSERT_OK(CreateSharedPool(1, &pool1));
  auto* a = Allocate(pool0);
  auto* c = Allocate(pool0);
  auto* local_mid = Allocate(pool0);
  auto* mid = Allocate(pool1);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(c, nullptr);
  ASSERT_NE(local_mid, nullptr);
  ASSERT_NE(mid, nullptr);

  // ---- flag pool: two families, AUTOMATIC placement, atomics at both ----
  iree_hal_atomic_operation_capabilities_t need = {};
  need.device_scope_32 = kWaitStore;
  need.system_scope_32 = kWaitStore;
  iree_hal_pool_t* flag_pool = nullptr;
  {
    iree_hal_pool_family_access_t fam[2] = {};
    for (int i = 0; i < 2; ++i) {
      fam[i].family = families_[i];
      fam[i].usage =
          IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE;
      fam[i].atomics.queue = need;
    }
    iree_hal_pool_scope_t scope = {};
    scope.family_count = 2;
    scope.families = fam;
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.placement =
        iree_hal_pool_placement_t{IREE_HAL_POOL_PLACEMENT_AUTOMATIC, 0};
    options.trace_name = IREE_SV("peer.flags");
    iree_status_t st = iree_hal_slab_pool_create(
        group_, scope, &options, iree_allocator_system(), &flag_pool);
    if (!iree_status_is_ok(st)) {
      ReportShort("flag pool (2 fam, AUTO, atomics both d32+s32)", st);
      iree_status_ignore(st);
      GTEST_SKIP() << "no peer-atomic flag pool";
    }
    pools_.push_back(flag_pool);
  }
  fprintf(stderr,
          "[aw] flag pool: 2 families, AUTOMATIC placement, "
          "atomics.queue d32+s32 = WAIT|STORE -> CREATED\n");
  for (int s = 0; s < 2; ++s) {
    const iree_hal_memory_site_t site = {IREE_HAL_MEMORY_SITE_QUEUE,
                                         families_[s]};
    iree_hal_memory_scope_t mscope = {};
    IREE_ASSERT_OK(
        iree_hal_device_group_resolve_memory_scope(group_, site, &mscope));
    const auto q = iree_hal_pool_query_atomic_operations(flag_pool, mscope);
    const auto z =
        iree_hal_pool_query_zero_compute_atomic_operations(flag_pool, mscope);
    fprintf(stderr,
            "[aw] flag pool at dev%d site: d32=0x%02x s32=0x%02x | "
            "zero-compute d32=0x%02x s32=0x%02x\n",
            s, q.device_scope_32, q.system_scope_32, z.device_scope_32,
            z.system_scope_32);
  }

  // ---- VRAM flag pool for the best-case LOCAL control ----
  iree_hal_pool_t* vram_flag_pool = nullptr;
  {
    iree_hal_atomic_operation_capabilities_t local_need = {};
    local_need.device_scope_32 = kWaitStore;
    iree_hal_pool_family_access_t fam = {};
    fam.family = families_[0];
    fam.usage =
        IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE;
    fam.atomics.queue = local_need;
    iree_hal_pool_scope_t scope = {};
    scope.family_count = 1;
    scope.families = &fam;
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.placement = PlacementFor(0);
    options.trace_name = IREE_SV("peer.flags.vram");
    iree_status_t st = iree_hal_slab_pool_create(
        group_, scope, &options, iree_allocator_system(), &vram_flag_pool);
    ReportShort("VRAM flag pool (1 fam dev0, place dev0, atomics d32)", st);
    if (iree_status_is_ok(st)) {
      pools_.push_back(vram_flag_pool);
    } else {
      iree_status_ignore(st);
      vram_flag_pool = nullptr;
    }
  }

  iree_hal_buffer_t* flags = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      flag_pool,
      iree_hal_make_pool_reservation_request(kFlagBufferSize, kFlagStride),
      iree_infinite_timeout(), &flags));
  buffers_.push_back(flags);
  iree_hal_buffer_t* vram_flags = nullptr;
  if (vram_flag_pool) {
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        vram_flag_pool,
        iree_hal_make_pool_reservation_request(kFlagBufferSize, kFlagStride),
        iree_infinite_timeout(), &vram_flags));
    buffers_.push_back(vram_flags);
  }

  // ---- semaphores: waiter chains and copy-completion, all SAME-device ----
  iree_hal_semaphore_t* sems[6] = {};  // w0,c0,w1,c1,w0b,c0b
  for (int i = 0; i < 6; ++i) {
    // index 3 is dev1's copy chain, 2 is dev1's waiter chain
    const int dev = (i == 2 || i == 3) ? 1 : 0;
    IREE_ASSERT_OK(iree_hal_semaphore_create(
        devices_[dev], IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
        IREE_HAL_SEMAPHORE_FLAG_NONE, &sems[i]));
  }
  uint64_t sv[6] = {0, 0, 0, 0, 0, 0};
  iree_hal_semaphore_t* sem_w0 = sems[0];
  iree_hal_semaphore_t* sem_c0 = sems[1];
  iree_hal_semaphore_t* sem_w1 = sems[2];
  iree_hal_semaphore_t* sem_c1 = sems[3];
  iree_hal_semaphore_t* sem_w0b = sems[4];
  iree_hal_semaphore_t* sem_c0b = sems[5];

  const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};

  // Running flag ticks. Never reset, so no ABA and no reset cost.
  uint32_t fwd_tick = 0, back_tick = 0, lfwd_tick = 0, lback_tick = 0;

  auto MakeWaitParamsCond = [](uint64_t value, bool system_scope,
                               bool use_equal) {
    iree_hal_atomic_wait_params_t p = {};
    p.value = value;
    p.mask = UINT64_C(0xFFFFFFFF);
    p.flags = IREE_HAL_ATOMIC_FLAG_ACQUIRE |
              (system_scope ? IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE : 0u);
    p.width = IREE_HAL_ATOMIC_WIDTH_32;
    // EQUAL is an ORDERING PROOF: the flag passes through every value, so an
    // exact-match wait can only ever be satisfied if the handshake is tight.
    // If any exchange ran ahead, its value would be missed and the chain
    // would hang instead of quietly returning a fast wrong answer.
    p.condition = use_equal
                      ? IREE_HAL_ATOMIC_WAIT_CONDITION_EQUAL
                      : IREE_HAL_ATOMIC_WAIT_CONDITION_UNSIGNED_GREATER_EQUAL;
    return p;
  };
  auto MakeWaitParams = [&](uint64_t value, bool system_scope) {
    return MakeWaitParamsCond(value, system_scope, false);
  };
  auto MakeStoreParams = [](uint64_t value, bool system_scope) {
    iree_hal_atomic_store_params_t p = {};
    p.value = value;
    p.flags = IREE_HAL_ATOMIC_FLAG_RELEASE |
              (system_scope ? IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE : 0u);
    p.width = IREE_HAL_ATOMIC_WIDTH_32;
    return p;
  };

  // Zero the flags once (host-ordered fill through the transfer path).
  IREE_ASSERT_OK(Fill(0, flags, 0u, kFlagBufferSize));
  if (vram_flags) {
    IREE_ASSERT_OK(Fill(0, vram_flags, 0u, kFlagBufferSize));
  }

  // =====================================================================
  // PHASE 1 -- does the wait really BLOCK on the peer's store?
  // A spin that passes because it never blocked proves nothing, so the
  // consumer is enqueued first and must make no progress for 20 ms.
  // =====================================================================
  fprintf(stderr, "\n[aw] ---- PHASE 1: blocking + peer visibility ----\n");
  IREE_ASSERT_OK(Fill(0, a, 0xA5A5A5A5u, kBytes));
  IREE_ASSERT_OK(Fill(0, c, 0xDEADBEEFu, kBytes));
  IREE_ASSERT_OK(Fill(1, mid, 0x11111111u, kBytes));
  {
    const uint32_t target = ++fwd_tick;
    uint64_t wv = ++sv[2], cv = ++sv[3];
    const iree_hal_semaphore_list_t sig_w1 = {1, &sem_w1, &wv};
    const iree_hal_semaphore_list_t sig_c1 = {1, &sem_c1, &cv};
    iree_status_t st = iree_hal_queue_atomic_wait(
        qw1, none, sig_w1, flags, kFwdOff, MakeWaitParams(target, true),
        nullptr);
    if (!iree_status_is_ok(st)) {
      ReportShort("queue_atomic_wait on dev1 (peer flag)", st);
      iree_status_ignore(st);
      FAIL() << "queue_atomic_wait rejected";
    }
    IREE_ASSERT_OK(iree_hal_queue_copy_linear(q1, sig_w1, sig_c1, mid, 0, c, 0,
                                              kBytes, nullptr,
                                              IREE_HAL_COPY_FLAG_NONE));
    IREE_ASSERT_OK(iree_hal_queue_flush(qw1));
    IREE_ASSERT_OK(iree_hal_queue_flush(q1));
    const iree_time_t deadline = iree_time_now() + 20000000;  // 20 ms
    while (iree_time_now() < deadline) {
    }
    uint64_t observed = 0;
    IREE_ASSERT_OK(iree_hal_semaphore_query(sem_c1, &observed));
    fprintf(stderr,
            "[aw] flag still 0 after 20 ms: sem_c1=%llu (expected %llu-1=%llu "
            "-> 0 progress means the wait really blocked)\n",
            (unsigned long long)observed, (unsigned long long)cv,
            (unsigned long long)(cv - 1));
    EXPECT_EQ(observed, cv - 1) << "atomic_wait did not block";

    // Producer: payload across the link, then the flag across the link.
    uint64_t pv = ++sv[1];
    const iree_hal_semaphore_list_t sig_c0 = {1, &sem_c0, &pv};
    IREE_ASSERT_OK(iree_hal_queue_copy_linear(q0, none, sig_c0, a, 0, mid, 0,
                                              kBytes, nullptr,
                                              IREE_HAL_COPY_FLAG_NONE));
    st = iree_hal_queue_atomic_store(q0, sig_c0, none, flags, kFwdOff,
                                     MakeStoreParams(target, true), nullptr);
    if (!iree_status_is_ok(st)) {
      ReportShort("queue_atomic_store dev0 -> peer-visible flag", st);
      iree_status_ignore(st);
      FAIL() << "queue_atomic_store rejected";
    }
    IREE_ASSERT_OK(iree_hal_queue_flush(q0));
    st = iree_hal_semaphore_list_wait(sig_c1, iree_make_timeout_ms(5000),
                                      IREE_ASYNC_WAIT_FLAG_NONE);
    if (!iree_status_is_ok(st)) {
      ReportShort("consumer completion after peer flag store", st);
      iree_status_ignore(st);
      FAIL() << "waiter never observed the peer store";
    }
    std::vector<uint32_t> rb(kBytes / 4, 0);
    IREE_ASSERT_OK(Download(0, c, rb.data(), kBytes));
    size_t bad = 0;
    for (uint32_t w : rb) {
      if (w != 0xA5A5A5A5u) ++bad;
    }
    uint32_t flag_value = 0;
    IREE_ASSERT_OK(Download(0, flags, &flag_value, sizeof(flag_value)));
    fprintf(stderr,
            "[aw] after the peer store: payload wrong words=%zu/%zu, flag "
            "value=%u (expected %u)\n",
            bad, rb.size(), flag_value, target);
    EXPECT_EQ(bad, 0u);
    EXPECT_EQ(flag_value, target);
  }

  // =====================================================================
  // PHASE 2 -- per-exchange value + payload verification.
  // Each rep writes a fresh pattern, so a wait that fired early leaves the
  // PREVIOUS pattern in c and the check fails. The flag value is read back
  // and compared every rep, not merely tested for liveness.
  // =====================================================================
  fprintf(stderr, "\n[aw] ---- PHASE 2: per-exchange correctness ----\n");
  {
    constexpr int kVerifyReps = 200;
    size_t payload_failures = 0, flag_failures = 0;
    for (int rep = 0; rep < kVerifyReps; ++rep) {
      const uint32_t pattern = 0x10000000u + (uint32_t)rep;
      IREE_ASSERT_OK(Fill(0, a, pattern, kBytes));
      const uint32_t target = ++fwd_tick;
      const uint32_t back_target = ++back_tick;
      uint64_t w1v = ++sv[2], c1v = ++sv[3], c0v = ++sv[1];
      const iree_hal_semaphore_list_t sig_w1 = {1, &sem_w1, &w1v};
      const iree_hal_semaphore_list_t sig_c1 = {1, &sem_c1, &c1v};
      const iree_hal_semaphore_list_t sig_c0 = {1, &sem_c0, &c0v};
      IREE_ASSERT_OK(iree_hal_queue_atomic_wait(
          qw1, none, sig_w1, flags, kFwdOff, MakeWaitParams(target, true),
          nullptr));
      IREE_ASSERT_OK(iree_hal_queue_copy_linear(q1, sig_w1, sig_c1, mid, 0, c,
                                                0, kBytes, nullptr,
                                                IREE_HAL_COPY_FLAG_NONE));
      IREE_ASSERT_OK(iree_hal_queue_atomic_store(
          q1, sig_c1, none, flags, kBackOff,
          MakeStoreParams(back_target, true), nullptr));
      IREE_ASSERT_OK(iree_hal_queue_copy_linear(q0, none, sig_c0, a, 0, mid, 0,
                                                kBytes, nullptr,
                                                IREE_HAL_COPY_FLAG_NONE));
      IREE_ASSERT_OK(iree_hal_queue_atomic_store(
          q0, sig_c0, none, flags, kFwdOff, MakeStoreParams(target, true),
          nullptr));
      IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
          sig_c1, iree_make_timeout_ms(5000), IREE_ASYNC_WAIT_FLAG_NONE));
      // Also drain the back store so the next rep starts clean.
      uint32_t words[2] = {0, 0};
      IREE_ASSERT_OK(Download(0, flags, &words[0], sizeof(uint32_t)));
      std::vector<uint32_t> rb(kBytes / 4, 0);
      IREE_ASSERT_OK(Download(0, c, rb.data(), kBytes));
      for (uint32_t w : rb) {
        if (w != pattern) {
          ++payload_failures;
          break;
        }
      }
      if (words[0] != target) ++flag_failures;
    }
    fprintf(stderr,
            "[aw] %d verified depth-1 peer atomic exchanges: payload "
            "mismatches=%zu, flag-value mismatches=%zu\n",
            kVerifyReps, payload_failures, flag_failures);
    EXPECT_EQ(payload_failures, 0u);
    EXPECT_EQ(flag_failures, 0u);
  }

  // =====================================================================
  // PHASE 3 -- timing. Every variant, one process, one run.
  // =====================================================================
  struct Variant {
    const char* label;
    bool semaphore_anchor;  // the original copy/copy chain
    bool peer;              // second hop on dev1 vs a second queue of dev0
    bool fwd_flag;          // forward edge is an atomic flag, not a semaphore
    bool back_flag;         // back-edge is an atomic flag, not a semaphore
    bool back_edge;         // is there a serial back-edge at all
    bool use_equal;         // exact-match wait: ordering proof
    bool vram;              // flags in dev0 VRAM instead of system memory
    int submissions_per_exchange;
  };
  const Variant kVariants[] = {
      {"ANCHOR  peer semaphore BACK-EDGE", true, true, false, false, true,
       false, false, 2},
      {"ANCHOR  local semaphore BACK-EDGE", true, false, false, false, true,
       false, false, 2},
      {"ATOMIC  peer flags, BOTH edges", false, true, true, true, true, false,
       false, 6},
      {"ATOMIC  peer flags, BOTH edges, EQUAL (ordering proof)", false, true,
       true, true, true, true, false, 6},
      {"ATOMIC  peer flags, NO back-edge (control)", false, true, true, false,
       false, false, false, 5},
      {"ATOMIC  peer flag back-edge only", false, true, false, true, true,
       false, false, 4},
      {"ATOMIC  local flag back-edge only (1 spinner)", false, false, false,
       true, true, false, false, 4},
      {"ATOMIC  local flags, BOTH edges (system mem)", false, false, true,
       true, true, false, false, 6},
      {"ATOMIC  local flags, BOTH edges (dev0 VRAM)", false, false, true, true,
       true, false, true, 6},
  };
  constexpr int kDepths[] = {1, 24, 48};
  constexpr int kIters = 120;
  constexpr int kWarmup = 20;

  // Second same-device semaphore for the kSemLocal anchor.
  iree_hal_semaphore_t* alt_semaphore = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      devices_[0], IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_NONE, &alt_semaphore));
  uint64_t alt_counter = 0;

  fprintf(stderr,
          "\n[aw] ==== ATOMIC-WAIT vs SEMAPHORE BACK-EDGE, payload %llu B "
          "(host wall clock, ns) ====\n",
          (unsigned long long)kBytes);

  for (const Variant& v : kVariants) {
    if (v.vram && !vram_flags) {
      fprintf(stderr, "[aw] --- %s --- SKIPPED (no VRAM atomic pool)\n",
              v.label);
      continue;
    }
    fprintf(stderr, "[aw] --- %s (%d submissions/exchange) --- load=%.2f\n",
            v.label, v.submissions_per_exchange, LoadAverage());
    fprintf(stderr, "[aw] %6s | %12s %12s %12s %12s | %10s\n", "depth",
            "total med", "total min", "total max", "total p90", "per-xchg");
    for (int depth : kDepths) {
      std::vector<int64_t> samples;
      iree_status_t failure = iree_ok_status();
      std::vector<uint64_t> out_p(depth), back_p(depth);
      for (int rep = 0; rep < kWarmup + kIters; ++rep) {
        const iree_time_t t0 = iree_time_now();
        iree_hal_semaphore_list_t final_wait = {0, nullptr, nullptr};
        uint64_t final_value = 0;
        iree_hal_semaphore_t* final_sem = nullptr;

        if (v.semaphore_anchor) {
          const bool peer = v.peer;
          iree_hal_semaphore_t** far_sem =
              peer ? &semaphores_[1] : &alt_semaphore;
          iree_hal_queue_t* far_queue = peer ? queues_[1] : q0b;
          iree_hal_buffer_t* hop = peer ? mid : local_mid;
          for (int k = 0; k < depth; ++k) {
            out_p[k] = ++counters_[0];
            back_p[k] = peer ? ++counters_[1] : ++alt_counter;
            const iree_hal_semaphore_list_t out_signal = {1, &semaphores_[0],
                                                          &out_p[k]};
            const iree_hal_semaphore_list_t back_signal = {1, far_sem,
                                                           &back_p[k]};
            const iree_hal_semaphore_list_t prev_back = {
                1, far_sem, &back_p[k - 1 < 0 ? 0 : k - 1]};
            failure = iree_hal_queue_copy_linear(
                q0, k > 0 ? prev_back : none, out_signal, a, 0, hop, 0, kBytes,
                nullptr, IREE_HAL_COPY_FLAG_NONE);
            if (!iree_status_is_ok(failure)) break;
            failure = iree_hal_queue_copy_linear(
                far_queue, out_signal, back_signal, hop, 0, c, 0, kBytes,
                nullptr, IREE_HAL_COPY_FLAG_NONE);
            if (!iree_status_is_ok(failure)) break;
          }
          final_sem = *far_sem;
          final_value = back_p[depth - 1];
        } else {
          // Flag-based chains. Producer and consumer waiters each get their
          // own queue, and each waiter chain is ordered by its own semaphore
          // so the waits are issued in order on that queue.
          const bool peer = v.peer;
          const bool both_edges = v.fwd_flag;
          const bool system_scope = !v.vram;
          iree_hal_buffer_t* fb = v.vram ? vram_flags : flags;
          const iree_device_size_t fwd_off =
              peer ? kFwdOff : kLocalFwdOff;
          const iree_device_size_t back_off =
              peer ? kBackOff : kLocalBackOff;
          uint32_t* fwd_counter = peer ? &fwd_tick : &lfwd_tick;
          uint32_t* back_counter = peer ? &back_tick : &lback_tick;
          iree_hal_buffer_t* hop = peer ? mid : local_mid;
          iree_hal_queue_t* cons_q = peer ? q1 : q0b;
          iree_hal_queue_t* cons_wq = peer ? qw1 : qw0b;
          iree_hal_semaphore_t* cons_w = peer ? sem_w1 : sem_w0b;
          iree_hal_semaphore_t* cons_c = peer ? sem_c1 : sem_c0b;
          uint64_t* cons_wv = peer ? &sv[2] : &sv[4];
          uint64_t* cons_cv = peer ? &sv[3] : &sv[5];

          for (int k = 0; k < depth; ++k) {
            // --- producer side on dev0 ---
            uint64_t prod_release = 0;
            if (k > 0 && v.back_edge && v.back_flag) {
              // Back-edge: dev0 spins on the flag dev1 stored.
              const uint64_t prev = *(&sv[0]);
              uint64_t wv = ++sv[0];
              const iree_hal_semaphore_list_t wait_prev = {1, &sem_w0,
                                                           (uint64_t*)&prev};
              const iree_hal_semaphore_list_t sig_w = {1, &sem_w0, &wv};
              failure = iree_hal_queue_atomic_wait(
                  qw0, wait_prev, sig_w, fb, back_off,
                  MakeWaitParamsCond(*back_counter, system_scope, v.use_equal),
                  nullptr);
              if (!iree_status_is_ok(failure)) break;
              prod_release = wv;
            }
            const uint64_t prod_wait_value = prod_release;
            uint64_t c0v = ++sv[1];
            const iree_hal_semaphore_list_t prod_wait = {
                1, &sem_w0, (uint64_t*)&prod_wait_value};
            const iree_hal_semaphore_list_t sig_c0 = {1, &sem_c0, &c0v};
            failure = iree_hal_queue_copy_linear(
                q0, (k > 0 && v.back_edge && v.back_flag) ? prod_wait : none,
                sig_c0, a, 0, hop, 0, kBytes, nullptr,
                IREE_HAL_COPY_FLAG_NONE);
            if (!iree_status_is_ok(failure)) break;

            const uint32_t fwd_target = ++(*fwd_counter);
            const uint32_t back_target = ++(*back_counter);
            if (both_edges) {
              failure = iree_hal_queue_atomic_store(
                  q0, sig_c0, none, fb, fwd_off,
                  MakeStoreParams(fwd_target, system_scope), nullptr);
              if (!iree_status_is_ok(failure)) break;
            }

            // --- consumer side ---
            uint64_t cons_release = 0;
            if (both_edges) {
              const uint64_t prev = *cons_wv;
              uint64_t wv = ++(*cons_wv);
              const iree_hal_semaphore_list_t wait_prev = {1, &cons_w,
                                                           (uint64_t*)&prev};
              const iree_hal_semaphore_list_t sig_w = {1, &cons_w, &wv};
              failure = iree_hal_queue_atomic_wait(
                  cons_wq, wait_prev, sig_w, fb, fwd_off,
                  MakeWaitParamsCond(fwd_target, system_scope, v.use_equal),
                  nullptr);
              if (!iree_status_is_ok(failure)) break;
              cons_release = wv;
            }
            uint64_t c1v = ++(*cons_cv);
            const iree_hal_semaphore_list_t cons_wait = {
                1, &cons_w, (uint64_t*)&cons_release};
            const iree_hal_semaphore_list_t sig_c1 = {1, &cons_c, &c1v};
            failure = iree_hal_queue_copy_linear(
                cons_q, both_edges ? cons_wait : sig_c0, sig_c1, hop, 0, c, 0,
                kBytes, nullptr, IREE_HAL_COPY_FLAG_NONE);
            if (!iree_status_is_ok(failure)) break;
            if (v.back_flag) {
              failure = iree_hal_queue_atomic_store(
                  cons_q, sig_c1, none, fb, back_off,
                  MakeStoreParams(back_target, system_scope), nullptr);
              if (!iree_status_is_ok(failure)) break;
            }
            final_sem = cons_c;
            final_value = c1v;
          }
        }
        if (!iree_status_is_ok(failure)) break;
        final_wait = iree_hal_semaphore_list_t{1, &final_sem, &final_value};
        failure = iree_hal_semaphore_list_wait(
            final_wait, iree_make_timeout_ms(30000),
            IREE_ASYNC_WAIT_FLAG_NONE);
        if (!iree_status_is_ok(failure)) break;
        const iree_time_t t1 = iree_time_now();
        if (rep >= kWarmup) samples.push_back((int64_t)(t1 - t0));
      }
      if (!iree_status_is_ok(failure)) {
        ReportShort(v.label, failure);
        iree_status_ignore(failure);
        fprintf(stderr, "[aw] %6d | FAILED / NOT EXPRESSIBLE\n", depth);
        fflush(stderr);
        continue;
      }
      const Stats s = Summarize(samples);
      fprintf(stderr, "[aw] %6d | %12.0f %12.0f %12.0f %12.0f | %10.0f\n",
              depth, s.median_ns, s.min_ns, s.max_ns, s.p90_ns,
              s.median_ns / (double)depth);
      fprintf(stderr, "[aw-csv] %s,%d,%d,%.0f,%.0f,%.0f,%.0f,%.2f\n", v.label,
              depth, s.n, s.median_ns, s.min_ns, s.max_ns, s.p90_ns,
              LoadAverage());
      fflush(stderr);
    }
  }
  fprintf(stderr, "[aw] final load average: %.2f\n", LoadAverage());
  fprintf(stderr, "[aw] ==== END ====\n");

  iree_hal_semaphore_release(alt_semaphore);
  for (int i = 0; i < 6; ++i) iree_hal_semaphore_release(sems[i]);
}

// ===========================================================================
// VRAM PEER-FLAG POOL MATRIX (THROWAWAY)
//
// AtomicPoolMatrix established that a PLACEMENT_REQUIRED (VRAM) buffer takes
// no peer-site atomics, so the validated AtomicWaitBackEdge flags live in
// AUTOMATIC (system-coherent) memory and every poll iteration crosses PCIe.
// This case isolates WHICH requirement refuses the VRAM route by varying the
// uncached request and the per-site scope independently.
// ===========================================================================
TEST_F(PeerBandwidthBenchmark, VramFlagMatrix) {
  const iree_hal_atomic_operation_flags_t kWait =
      IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT;
  const iree_hal_atomic_operation_flags_t kStore =
      IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;
  const iree_hal_atomic_operation_flags_t kWaitStore = kWait | kStore;

  // Per-family request: which ops at which scope, as queue or program site.
  struct Site {
    iree_hal_atomic_operation_flags_t ops;
    bool system_scope;
    bool program;  // request atomics.program instead of atomics.queue
  };
  struct Cell {
    const char* label;
    int family_count;
    int place;  // -1 AUTOMATIC
    bool uncached;
    Site sites[2];
  };
  const Cell kCells[] = {
      // --- the recipe that already works: owner-only, device scope ---
      {"1fam dev0, place dev0, cached,   d32 W|S @dev0", 1, 0, false,
       {{kWaitStore, false, false}, {}}},
      {"1fam dev0, place dev0, UNCACHED, d32 W|S @dev0", 1, 0, true,
       {{kWaitStore, false, false}, {}}},
      {"1fam dev0, place dev0, UNCACHED, s32 W|S @dev0", 1, 0, true,
       {{kWaitStore, true, false}, {}}},
      // --- peer present, but only the owner needs atomics ---
      {"2fam, place dev0, cached,   d32 W|S @dev0 only", 2, 0, false,
       {{kWaitStore, false, false}, {}}},
      {"2fam, place dev0, UNCACHED, d32 W|S @dev0 only", 2, 0, true,
       {{kWaitStore, false, false}, {}}},
      // --- the vLLM shape: owner polls local, peer stores at system scope ---
      {"2fam, place dev0, UNCACHED, d32 W|S @dev0 + s32 S @dev1", 2, 0, true,
       {{kWaitStore, false, false}, {kStore, true, false}}},
      {"2fam, place dev0, UNCACHED, s32 W|S @dev0 + s32 S @dev1", 2, 0, true,
       {{kWaitStore, true, false}, {kStore, true, false}}},
      {"2fam, place dev0, UNCACHED, s32 W|S both", 2, 0, true,
       {{kWaitStore, true, false}, {kWaitStore, true, false}}},
      {"2fam, place dev0, cached,   s32 W|S both", 2, 0, false,
       {{kWaitStore, true, false}, {kWaitStore, true, false}}},
      {"2fam, place dev0, UNCACHED, d32 W|S both", 2, 0, true,
       {{kWaitStore, false, false}, {kWaitStore, false, false}}},
      // --- program-site spelling of the same requests ---
      {"2fam, place dev0, UNCACHED, PROGRAM s32 W|S both", 2, 0, true,
       {{kWaitStore, true, true}, {kWaitStore, true, true}}},
      {"2fam, place dev0, UNCACHED, PROGRAM s32 W@dev0 S@dev1", 2, 0, true,
       {{kWait, true, true}, {kStore, true, true}}},
      // --- same requests with automatic placement, for contrast ---
      {"2fam, place AUTO, UNCACHED, s32 W|S both", 2, -1, true,
       {{kWaitStore, true, false}, {kWaitStore, true, false}}},
      {"2fam, place AUTO, cached,   s32 W|S both", 2, -1, false,
       {{kWaitStore, true, false}, {kWaitStore, true, false}}},
  };

  fprintf(stderr, "\n[vx] ==== VRAM PEER-FLAG POOL MATRIX ====\n");
  for (const Cell& c : kCells) {
    iree_hal_pool_family_access_t fam[2] = {};
    for (int i = 0; i < c.family_count; ++i) {
      fam[i].family = families_[i];
      fam[i].usage =
          IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE;
      if (c.uncached) {
        fam[i].requirements |= IREE_HAL_POOL_ACCESS_REQUIRE_UNCACHED;
      }
      if (!c.sites[i].ops) continue;
      iree_hal_atomic_operation_capabilities_t need = {};
      if (c.sites[i].system_scope) {
        need.system_scope_32 = c.sites[i].ops;
      } else {
        need.device_scope_32 = c.sites[i].ops;
      }
      if (c.sites[i].program) {
        fam[i].atomics.program = need;
      } else {
        fam[i].atomics.queue = need;
      }
    }
    iree_hal_pool_scope_t scope = {};
    scope.family_count = (iree_host_size_t)c.family_count;
    scope.families = fam;
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.placement = c.place < 0
                            ? iree_hal_pool_placement_t{
                                  IREE_HAL_POOL_PLACEMENT_AUTOMATIC, 0}
                            : PlacementFor(c.place);
    options.trace_name = IREE_SV("peer.vram.matrix");
    iree_hal_pool_t* pool = nullptr;
    iree_status_t status = iree_hal_slab_pool_create(
        group_, scope, &options, iree_allocator_system(), &pool);
    ReportShort(c.label, status);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      continue;
    }
    pools_.push_back(pool);
    iree_hal_pool_capabilities_t caps = {};
    iree_hal_pool_query_capabilities(pool, &caps);
    fprintf(stderr,
            "[vx]     memory_type=0x%04x device_local=%d placement_mode=%d\n",
            (unsigned)caps.memory_type,
            iree_all_bits_set(caps.memory_type,
                              IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL)
                ? 1
                : 0,
            (int)caps.placement.mode);
    for (int s = 0; s < c.family_count; ++s) {
      for (int kind = 0; kind < 2; ++kind) {
        const iree_hal_memory_site_t site = {
            kind ? IREE_HAL_MEMORY_SITE_PROGRAM : IREE_HAL_MEMORY_SITE_QUEUE,
            families_[s]};
        iree_hal_memory_scope_t mscope = {};
        IREE_ASSERT_OK(
            iree_hal_device_group_resolve_memory_scope(group_, site, &mscope));
        const auto q = iree_hal_pool_query_atomic_operations(pool, mscope);
        fprintf(stderr,
                "[vx]     dev%d %-7s d32=0x%02x d64=0x%02x s32=0x%02x "
                "s64=0x%02x\n",
                s, kind ? "program" : "queue", q.device_scope_32,
                q.device_scope_64, q.system_scope_32, q.system_scope_64);
      }
    }
  }
  fprintf(stderr, "[vx] ==== END VRAM PEER-FLAG POOL MATRIX ====\n");
}

// ===========================================================================
// LOCAL-VRAM PEER-FLAG BACK EDGE (THROWAWAY)
//
// AtomicWaitBackEdge keeps its flags in AUTOMATIC (system-coherent) storage,
// so every spin iteration of the waiting shader crosses PCIe to host DRAM and
// the peer's flag publication crosses it again. vLLM instead pushes the flag
// OUTWARD into the peer's own memory and spins on a LOCAL copy.
//
// VramFlagMatrix established that this placement is expressible today as long
// as only the OWNER's site needs atomics:
//   "2fam, place devN, UNCACHED, d32 W|S @devN only"  -> OK
// so the flag lives in the waiter's own uncached VRAM, the waiter polls it at
// device scope (uncached, so the poll reaches the memory controller rather
// than a stale L2 line), and the remote publisher writes it with an ordinary
// 4-byte transfer ordered behind its payload by the existing semaphore edge.
// Submission count per exchange is identical to the system-memory variant.
// ===========================================================================
TEST_F(PeerBandwidthBenchmark, VramFlagBackEdge) {
  constexpr iree_device_size_t kBytes = 4608u;
  constexpr iree_device_size_t kFlagStride = 4096u;
  constexpr iree_device_size_t kFlagBufferSize = 64u * 1024u;
  constexpr iree_device_size_t kFwdOff = 0u;
  constexpr iree_device_size_t kBackOff = kFlagStride;

  const iree_hal_atomic_operation_flags_t kWaitStore =
      IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
      IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;

  const auto* spec0 =
      iree_hal_device_spec_queues(iree_hal_device_spec(devices_[0]));
  const auto* spec1 =
      iree_hal_device_spec_queues(iree_hal_device_spec(devices_[1]));
  ASSERT_GE(spec0->families[0].provisioned_queue_count, 2u);
  ASSERT_GE(spec1->families[0].provisioned_queue_count, 2u);
  iree_hal_queue_t* q0 = queues_[0];
  iree_hal_queue_t* qw0 = iree_hal_device_queue(devices_[0], 0, 1);
  iree_hal_queue_t* q1 = queues_[1];
  iree_hal_queue_t* qw1 = iree_hal_device_queue(devices_[1], 0, 1);
  ASSERT_NE(qw0, nullptr);
  ASSERT_NE(qw1, nullptr);

  // ---- payload pools (VRAM, placement REQUIRED; existing recipe) ----
  iree_hal_pool_t* pool0 = nullptr;
  iree_hal_pool_t* pool1 = nullptr;
  IREE_ASSERT_OK(CreateSharedPool(0, &pool0));
  IREE_ASSERT_OK(CreateSharedPool(1, &pool1));
  auto* a = Allocate(pool0);
  auto* c = Allocate(pool0);
  auto* mid = Allocate(pool1);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(c, nullptr);
  ASSERT_NE(mid, nullptr);

  // ---- flag pools ----
  // owner_index polls; the other device publishes with a transfer.
  auto CreateVramFlagPool = [&](int owner_index,
                                iree_hal_pool_t** out_pool) -> iree_status_t {
    *out_pool = nullptr;
    // vLLM's shape: the owner polls its OWN uncached VRAM at device scope,
    // the peer publishes at system scope so the store leaves its endpoint.
    iree_hal_atomic_operation_capabilities_t owner_need = {};
    owner_need.device_scope_32 = kWaitStore;
    iree_hal_atomic_operation_capabilities_t peer_need = {};
    peer_need.system_scope_32 = IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;
    iree_hal_pool_family_access_t fam[2] = {};
    for (int i = 0; i < 2; ++i) {
      fam[i].family = families_[i];
      fam[i].usage =
          IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE;
      fam[i].requirements |= IREE_HAL_POOL_ACCESS_REQUIRE_UNCACHED;
      fam[i].atomics.queue = i == owner_index ? owner_need : peer_need;
    }
    iree_hal_pool_scope_t scope = {};
    scope.family_count = 2;
    scope.families = fam;
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.placement = PlacementFor(owner_index);
    options.trace_name = IREE_SV("peer.flags.vram");
    iree_hal_pool_t* pool = nullptr;
    IREE_RETURN_IF_ERROR(iree_hal_slab_pool_create(
        group_, scope, &options, iree_allocator_system(), &pool));
    pools_.push_back(pool);
    *out_pool = pool;
    return iree_ok_status();
  };

  iree_hal_pool_t* vram_pool0 = nullptr;  // back flag: dev0 polls
  iree_hal_pool_t* vram_pool1 = nullptr;  // fwd flag:  dev1 polls
  {
    iree_status_t st = CreateVramFlagPool(0, &vram_pool0);
    ReportShort("VRAM flag pool owner dev0 (2 fam, place dev0, UNCACHED)", st);
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
      GTEST_SKIP() << "no local-VRAM flag pool on dev0";
    }
    st = CreateVramFlagPool(1, &vram_pool1);
    ReportShort("VRAM flag pool owner dev1 (2 fam, place dev1, UNCACHED)", st);
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
      GTEST_SKIP() << "no local-VRAM flag pool on dev1";
    }
    for (int s = 0; s < 2; ++s) {
      const iree_hal_memory_site_t site = {IREE_HAL_MEMORY_SITE_QUEUE,
                                           families_[s]};
      iree_hal_memory_scope_t mscope = {};
      IREE_ASSERT_OK(
          iree_hal_device_group_resolve_memory_scope(group_, site, &mscope));
      const auto q = iree_hal_pool_query_atomic_operations(vram_pool0, mscope);
      fprintf(stderr, "[vb] dev0-owned VRAM flag pool at dev%d: d32=0x%02x "
                      "s32=0x%02x\n", s, q.device_scope_32, q.system_scope_32);
    }
  }
  // System-memory control pool, the AtomicWaitBackEdge shape.
  iree_hal_pool_t* sys_pool = nullptr;
  {
    iree_hal_atomic_operation_capabilities_t need = {};
    need.device_scope_32 = kWaitStore;
    need.system_scope_32 = kWaitStore;
    iree_hal_pool_family_access_t fam[2] = {};
    for (int i = 0; i < 2; ++i) {
      fam[i].family = families_[i];
      fam[i].usage =
          IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE;
      fam[i].atomics.queue = need;
    }
    iree_hal_pool_scope_t scope = {};
    scope.family_count = 2;
    scope.families = fam;
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.placement =
        iree_hal_pool_placement_t{IREE_HAL_POOL_PLACEMENT_AUTOMATIC, 0};
    options.trace_name = IREE_SV("peer.flags.sys");
    iree_status_t st = iree_hal_slab_pool_create(
        group_, scope, &options, iree_allocator_system(), &sys_pool);
    ReportShort("SYSTEM flag pool (2 fam, AUTO, d32+s32)", st);
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
      sys_pool = nullptr;
    } else {
      pools_.push_back(sys_pool);
    }
  }

  auto AllocFlags = [&](iree_hal_pool_t* pool) -> iree_hal_buffer_t* {
    iree_hal_buffer_t* buffer = nullptr;
    IREE_EXPECT_OK(iree_hal_pool_allocate_buffer(
        pool, iree_hal_make_pool_reservation_request(kFlagBufferSize,
                                                     kFlagStride),
        iree_infinite_timeout(), &buffer));
    if (buffer) buffers_.push_back(buffer);
    return buffer;
  };
  iree_hal_buffer_t* vflag0 = AllocFlags(vram_pool0);
  iree_hal_buffer_t* vflag1 = AllocFlags(vram_pool1);
  iree_hal_buffer_t* sflags = sys_pool ? AllocFlags(sys_pool) : nullptr;
  ASSERT_NE(vflag0, nullptr);
  ASSERT_NE(vflag1, nullptr);

  // ---- semaphores, all SAME-device ----
  iree_hal_semaphore_t* sems[4] = {};  // w0,c0 on dev0; w1,c1 on dev1
  for (int i = 0; i < 4; ++i) {
    IREE_ASSERT_OK(iree_hal_semaphore_create(
        devices_[i / 2], IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
        IREE_HAL_SEMAPHORE_FLAG_NONE, &sems[i]));
  }
  uint64_t sv[4] = {0, 0, 0, 0};
  iree_hal_semaphore_t* sem_w0 = sems[0];
  iree_hal_semaphore_t* sem_c0 = sems[1];
  iree_hal_semaphore_t* sem_w1 = sems[2];
  iree_hal_semaphore_t* sem_c1 = sems[3];
  const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};

  uint32_t fwd_tick = 0, back_tick = 0;

  auto MakeWaitParams = [](uint64_t value, bool system_scope, bool use_equal) {
    iree_hal_atomic_wait_params_t p = {};
    p.value = value;
    p.mask = UINT64_C(0xFFFFFFFF);
    p.flags = IREE_HAL_ATOMIC_FLAG_ACQUIRE |
              (system_scope ? IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE : 0u);
    p.width = IREE_HAL_ATOMIC_WIDTH_32;
    p.condition = use_equal
                      ? IREE_HAL_ATOMIC_WAIT_CONDITION_EQUAL
                      : IREE_HAL_ATOMIC_WAIT_CONDITION_UNSIGNED_GREATER_EQUAL;
    return p;
  };
  auto MakeStoreParams = [](uint64_t value, bool system_scope) {
    iree_hal_atomic_store_params_t p = {};
    p.value = value;
    p.flags = IREE_HAL_ATOMIC_FLAG_RELEASE |
              (system_scope ? IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE : 0u);
    p.width = IREE_HAL_ATOMIC_WIDTH_32;
    return p;
  };
  // Publishes |value| with one system-scope shader store into the peer's
  // uncached VRAM: the recipe the relaxed native qualification now admits.
  auto PublishByPeerAtomic = [&](iree_hal_queue_t* queue,
                                 iree_hal_semaphore_list_t wait,
                                 iree_hal_semaphore_list_t signal,
                                 iree_hal_buffer_t* flags,
                                 iree_device_size_t offset,
                                 uint32_t value) -> iree_status_t {
    return iree_hal_queue_atomic_store(queue, wait, signal, flags, offset,
                                       MakeStoreParams(value, true), nullptr);
  };

  IREE_ASSERT_OK(Fill(0, vflag0, 0u, kFlagBufferSize));
  IREE_ASSERT_OK(Fill(1, vflag1, 0u, kFlagBufferSize));
  if (sflags) {
    IREE_ASSERT_OK(Fill(0, sflags, 0u, kFlagBufferSize));
  }

  // =====================================================================
  // PHASE 1 -- does a device-scope wait on LOCAL uncached VRAM really block
  // and then observe the PEER's ordinary transfer write?
  // =====================================================================
  fprintf(stderr, "\n[vb] ---- PHASE 1: blocking + peer visibility ----\n");
  IREE_ASSERT_OK(Fill(0, a, 0xA5A5A5A5u, kBytes));
  IREE_ASSERT_OK(Fill(0, c, 0xDEADBEEFu, kBytes));
  IREE_ASSERT_OK(Fill(1, mid, 0x11111111u, kBytes));
  {
    const uint32_t target = ++fwd_tick;
    uint64_t wv = ++sv[2], cv = ++sv[3];
    const iree_hal_semaphore_list_t sig_w1 = {1, &sem_w1, &wv};
    const iree_hal_semaphore_list_t sig_c1 = {1, &sem_c1, &cv};
    iree_status_t st = iree_hal_queue_atomic_wait(
        qw1, none, sig_w1, vflag1, kFwdOff, MakeWaitParams(target, false, false),
        nullptr);
    if (!iree_status_is_ok(st)) {
      ReportShort("queue_atomic_wait on dev1 local VRAM flag", st);
      iree_status_ignore(st);
      FAIL() << "queue_atomic_wait rejected";
    }
    IREE_ASSERT_OK(iree_hal_queue_copy_linear(q1, sig_w1, sig_c1, mid, 0, c, 0,
                                              kBytes, nullptr,
                                              IREE_HAL_COPY_FLAG_NONE));
    IREE_ASSERT_OK(iree_hal_queue_flush(qw1));
    IREE_ASSERT_OK(iree_hal_queue_flush(q1));
    const iree_time_t deadline = iree_time_now() + 20000000;  // 20 ms
    while (iree_time_now() < deadline) {
    }
    uint64_t observed = 0;
    IREE_ASSERT_OK(iree_hal_semaphore_query(sem_c1, &observed));
    fprintf(stderr,
            "[vb] flag still 0 after 20 ms: sem_c1=%llu (expected %llu)\n",
            (unsigned long long)observed, (unsigned long long)(cv - 1));
    EXPECT_EQ(observed, cv - 1) << "atomic_wait did not block";

    uint64_t pv = ++sv[1];
    const iree_hal_semaphore_list_t sig_c0 = {1, &sem_c0, &pv};
    IREE_ASSERT_OK(iree_hal_queue_copy_linear(q0, none, sig_c0, a, 0, mid, 0,
                                              kBytes, nullptr,
                                              IREE_HAL_COPY_FLAG_NONE));
    st = PublishByPeerAtomic(q0, sig_c0, none, vflag1, kFwdOff, target);
    if (!iree_status_is_ok(st)) {
      ReportShort("system-scope atomic_store dev0 -> dev1 VRAM flag", st);
      iree_status_ignore(st);
      FAIL() << "peer flag publication rejected";
    }
    IREE_ASSERT_OK(iree_hal_queue_flush(q0));
    st = iree_hal_semaphore_list_wait(sig_c1, iree_make_timeout_ms(5000),
                                      IREE_ASYNC_WAIT_FLAG_NONE);
    if (!iree_status_is_ok(st)) {
      ReportShort("consumer completion after peer transfer publish", st);
      iree_status_ignore(st);
      FAIL() << "local-VRAM waiter never observed the peer write";
    }
    std::vector<uint32_t> rb(kBytes / 4, 0);
    IREE_ASSERT_OK(Download(0, c, rb.data(), kBytes));
    size_t bad = 0;
    for (uint32_t w : rb) {
      if (w != 0xA5A5A5A5u) ++bad;
    }
    uint32_t flag_value = 0;
    IREE_ASSERT_OK(Download(1, vflag1, &flag_value, sizeof(flag_value)));
    fprintf(stderr,
            "[vb] after the peer transfer: payload wrong words=%zu/%zu, flag "
            "value=%u (expected %u)\n",
            bad, rb.size(), flag_value, target);
    EXPECT_EQ(bad, 0u);
    EXPECT_EQ(flag_value, target);
  }

  // =====================================================================
  // PHASE 2 -- per-exchange value + payload verification, EQUAL condition
  // so a wait that fired on a stale or skipped value hangs instead of
  // quietly returning a wrong answer.
  // =====================================================================
  fprintf(stderr, "\n[vb] ---- PHASE 2: per-exchange correctness ----\n");
  {
    constexpr int kVerifyReps = 200;
    size_t payload_failures = 0, flag_failures = 0;
    for (int rep = 0; rep < kVerifyReps; ++rep) {
      const uint32_t pattern = 0x20000000u + (uint32_t)rep;
      IREE_ASSERT_OK(Fill(0, a, pattern, kBytes));
      const uint32_t target = ++fwd_tick;
      const uint32_t back_target = ++back_tick;
      uint64_t w1v = ++sv[2], c1v = ++sv[3], c0v = ++sv[1], w0v = ++sv[0];
      const iree_hal_semaphore_list_t sig_w1 = {1, &sem_w1, &w1v};
      const iree_hal_semaphore_list_t sig_c1 = {1, &sem_c1, &c1v};
      const iree_hal_semaphore_list_t sig_c0 = {1, &sem_c0, &c0v};
      const iree_hal_semaphore_list_t sig_w0 = {1, &sem_w0, &w0v};
      IREE_ASSERT_OK(iree_hal_queue_atomic_wait(
          qw1, none, sig_w1, vflag1, kFwdOff,
          MakeWaitParams(target, false, true), nullptr));
      IREE_ASSERT_OK(iree_hal_queue_copy_linear(q1, sig_w1, sig_c1, mid, 0, c,
                                                0, kBytes, nullptr,
                                                IREE_HAL_COPY_FLAG_NONE));
      IREE_ASSERT_OK(PublishByPeerAtomic(q1, sig_c1, none, vflag0, kBackOff,
                                         back_target));
      IREE_ASSERT_OK(iree_hal_queue_copy_linear(q0, none, sig_c0, a, 0, mid, 0,
                                                kBytes, nullptr,
                                                IREE_HAL_COPY_FLAG_NONE));
      IREE_ASSERT_OK(
          PublishByPeerAtomic(q0, sig_c0, none, vflag1, kFwdOff, target));
      IREE_ASSERT_OK(iree_hal_queue_atomic_wait(
          qw0, none, sig_w0, vflag0, kBackOff,
          MakeWaitParams(back_target, false, true), nullptr));
      IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
          sig_w0, iree_make_timeout_ms(5000), IREE_ASYNC_WAIT_FLAG_NONE));
      uint32_t word = 0;
      IREE_ASSERT_OK(Download(1, vflag1, &word, sizeof(word)));
      std::vector<uint32_t> rb(kBytes / 4, 0);
      IREE_ASSERT_OK(Download(0, c, rb.data(), kBytes));
      for (uint32_t w : rb) {
        if (w != pattern) {
          ++payload_failures;
          break;
        }
      }
      if (word != target) ++flag_failures;
    }
    fprintf(stderr,
            "[vb] %d verified depth-1 local-VRAM exchanges: payload "
            "mismatches=%zu, flag-value mismatches=%zu\n",
            kVerifyReps, payload_failures, flag_failures);
    EXPECT_EQ(payload_failures, 0u);
    EXPECT_EQ(flag_failures, 0u);
  }

  // =====================================================================
  // PHASE 3 -- timing. 6 submissions per exchange either way.
  // =====================================================================
  // Each edge's flag is placed independently: SYS = AUTOMATIC (host) storage
  // polled across PCIe, VRAM = the waiter's own uncached VRAM published by the
  // peer's system-scope shader store.
  struct Variant {
    const char* label;
    bool fwd_local;
    bool back_local;
    bool use_equal;
    bool back_edge;
  };
  const Variant kVariants[] = {
      {"fwd SYS  back SYS  (control, = AtomicWaitBackEdge)", false, false,
       false, true},
      {"fwd VRAM back VRAM", true, true, false, true},
      {"fwd SYS  back VRAM", false, true, false, true},
      {"fwd VRAM back SYS", true, false, false, true},
      {"fwd SYS  back VRAM, EQUAL (ordering proof)", false, true, true, true},
      {"fwd VRAM back VRAM, EQUAL (ordering proof)", true, true, true, true},
      {"fwd SYS  no back-edge (control)", false, false, false, false},
      {"fwd VRAM no back-edge (control)", true, false, false, false},
  };
  constexpr int kDepths[] = {1, 24, 48};
  constexpr int kIters = 120;
  constexpr int kWarmup = 20;

  fprintf(stderr,
          "\n[vb] ==== LOCAL-VRAM vs SYSTEM-MEMORY PEER FLAGS, payload %llu B "
          "(host wall clock, ns) ====\n",
          (unsigned long long)kBytes);
  for (const Variant& v : kVariants) {
    if ((!v.fwd_local || !v.back_local) && !sflags) {
      fprintf(stderr, "[vb] --- %s --- SKIPPED (no system flag pool)\n",
              v.label);
      continue;
    }
    fprintf(stderr, "[vb] --- %s --- load=%.2f\n", v.label, LoadAverage());
    fprintf(stderr, "[vb] %6s | %12s %12s %12s %12s | %10s\n", "depth",
            "total med", "total min", "total max", "total p90", "per-xchg");
    for (int depth : kDepths) {
      std::vector<int64_t> samples;
      iree_status_t failure = iree_ok_status();
      for (int rep = 0; rep < kWarmup + kIters; ++rep) {
        const iree_time_t t0 = iree_time_now();
        iree_hal_semaphore_t* final_sem = nullptr;
        uint64_t final_value = 0;
        for (int k = 0; k < depth; ++k) {
          const uint32_t fwd_target = ++fwd_tick;
          const uint32_t back_target = ++back_tick;
          // --- producer side on dev0: wait on the previous back flag ---
          uint64_t prod_release = 0;
          if (k > 0 && v.back_edge) {
            const uint64_t prev = sv[0];
            uint64_t wv = ++sv[0];
            const iree_hal_semaphore_list_t wait_prev = {1, &sem_w0,
                                                         (uint64_t*)&prev};
            const iree_hal_semaphore_list_t sig_w = {1, &sem_w0, &wv};
            failure = iree_hal_queue_atomic_wait(
                qw0, wait_prev, sig_w, v.back_local ? vflag0 : sflags, kBackOff,
                MakeWaitParams(back_tick - 1, !v.back_local, v.use_equal),
                nullptr);
            if (!iree_status_is_ok(failure)) break;
            prod_release = wv;
          }
          const uint64_t prod_wait_value = prod_release;
          uint64_t c0v = ++sv[1];
          const iree_hal_semaphore_list_t prod_wait = {
              1, &sem_w0, (uint64_t*)&prod_wait_value};
          const iree_hal_semaphore_list_t sig_c0 = {1, &sem_c0, &c0v};
          failure = iree_hal_queue_copy_linear(
              q0, (k > 0 && v.back_edge) ? prod_wait : none, sig_c0, a, 0, mid,
              0, kBytes, nullptr, IREE_HAL_COPY_FLAG_NONE);
          if (!iree_status_is_ok(failure)) break;
          iree_hal_buffer_t* const fwd_flags = v.fwd_local ? vflag1 : sflags;
          failure = PublishByPeerAtomic(q0, sig_c0, none, fwd_flags, kFwdOff,
                                        fwd_target);
          if (!iree_status_is_ok(failure)) break;

          // --- consumer side on dev1 ---
          const uint64_t prev1 = sv[2];
          uint64_t w1v = ++sv[2];
          const iree_hal_semaphore_list_t wait_prev1 = {1, &sem_w1,
                                                        (uint64_t*)&prev1};
          const iree_hal_semaphore_list_t sig_w1 = {1, &sem_w1, &w1v};
          failure = iree_hal_queue_atomic_wait(
              qw1, wait_prev1, sig_w1, fwd_flags, kFwdOff,
              MakeWaitParams(fwd_target, !v.fwd_local, v.use_equal), nullptr);
          if (!iree_status_is_ok(failure)) break;
          uint64_t c1v = ++sv[3];
          const iree_hal_semaphore_list_t sig_c1 = {1, &sem_c1, &c1v};
          failure = iree_hal_queue_copy_linear(q1, sig_w1, sig_c1, mid, 0, c, 0,
                                               kBytes, nullptr,
                                               IREE_HAL_COPY_FLAG_NONE);
          if (!iree_status_is_ok(failure)) break;
          if (v.back_edge) {
            iree_hal_buffer_t* const back_flags =
                v.back_local ? vflag0 : sflags;
            failure = PublishByPeerAtomic(q1, sig_c1, none, back_flags,
                                          kBackOff, back_target);
            if (!iree_status_is_ok(failure)) break;
          }
          final_sem = sem_c1;
          final_value = c1v;
        }
        if (!iree_status_is_ok(failure)) break;
        const iree_hal_semaphore_list_t final_wait = {1, &final_sem,
                                                      &final_value};
        failure = iree_hal_semaphore_list_wait(final_wait,
                                               iree_make_timeout_ms(30000),
                                               IREE_ASYNC_WAIT_FLAG_NONE);
        if (!iree_status_is_ok(failure)) break;
        const iree_time_t t1 = iree_time_now();
        if (rep >= kWarmup) samples.push_back((int64_t)(t1 - t0));
      }
      if (!iree_status_is_ok(failure)) {
        ReportShort(v.label, failure);
        iree_status_ignore(failure);
        fprintf(stderr, "[vb] %6d | FAILED / NOT EXPRESSIBLE\n", depth);
        fflush(stderr);
        continue;
      }
      const Stats s = Summarize(samples);
      fprintf(stderr, "[vb] %6d | %12.0f %12.0f %12.0f %12.0f | %10.0f\n",
              depth, s.median_ns, s.min_ns, s.max_ns, s.p90_ns,
              s.median_ns / (double)depth);
      fprintf(stderr, "[vb-csv] %s,%d,%d,%.0f,%.0f,%.0f,%.0f,%.2f\n", v.label,
              depth, s.n, s.median_ns, s.min_ns, s.max_ns, s.p90_ns,
              LoadAverage());
      fflush(stderr);
    }
  }
  fprintf(stderr, "[vb] final load average: %.2f\n", LoadAverage());
  fprintf(stderr, "[vb] ==== END ====\n");
  for (int i = 0; i < 4; ++i) iree_hal_semaphore_release(sems[i]);
}

// ===========================================================================
// ONE-SUBMISSION-PER-SIDE COMMAND-BUFFER EXCHANGE (THROWAWAY)
//
// VramFlagBackEdge showed the serial back edge still costs ~12 us even with
// the flag in the waiter's own VRAM, so the cost is not the poll: it is the
// six serialized SUBMISSIONS the exchange is built from (back-wait, copy,
// fwd-store, fwd-wait, copy, back-store), each paying its own launch and
// retirement latency because queue submissions are not FIFO.
//
// A command buffer belongs to one queue family on one device, so it cannot
// span the peer edge, but it can collapse each side's three operations into
// ONE submission: 2 per exchange instead of 6. Recorded command buffers carry
// immediate values, so the handshake is sense-reversing (two pre-recorded
// buffers per side alternating on the low bit) instead of monotonic ticks:
//   dev0 CB[v]: wait(back == v)  copy a -> mid   release  store(fwd  = v)
//   dev1 CB[v]: wait(fwd  == v)  copy mid -> c   release  store(back = 1 - v)
// With fwd = 1 and back = 0 initially, an even-length chain returns the flags
// to their initial state, so repetitions need no reset inside the timing loop.
// ===========================================================================
TEST_F(PeerBandwidthBenchmark, CommandBufferExchange) {
  constexpr iree_device_size_t kBytes = 4608u;
  constexpr iree_device_size_t kFlagStride = 4096u;
  constexpr iree_device_size_t kFlagBufferSize = 64u * 1024u;
  constexpr iree_device_size_t kFwdOff = 0u;
  constexpr iree_device_size_t kBackOff = kFlagStride;

  const iree_hal_atomic_operation_flags_t kWaitStore =
      IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
      IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;

  iree_hal_queue_t* q0 = queues_[0];
  iree_hal_queue_t* q1 = queues_[1];

  iree_hal_pool_t* pool0 = nullptr;
  iree_hal_pool_t* pool1 = nullptr;
  IREE_ASSERT_OK(CreateSharedPool(0, &pool0));
  IREE_ASSERT_OK(CreateSharedPool(1, &pool1));
  auto* a = Allocate(pool0);
  auto* c = Allocate(pool0);
  auto* mid = Allocate(pool1);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(c, nullptr);
  ASSERT_NE(mid, nullptr);

  auto CreateVramFlagPool = [&](int owner_index,
                                iree_hal_pool_t** out_pool) -> iree_status_t {
    *out_pool = nullptr;
    iree_hal_atomic_operation_capabilities_t owner_need = {};
    owner_need.device_scope_32 = kWaitStore;
    iree_hal_atomic_operation_capabilities_t peer_need = {};
    peer_need.system_scope_32 = IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;
    iree_hal_pool_family_access_t fam[2] = {};
    for (int i = 0; i < 2; ++i) {
      fam[i].family = families_[i];
      fam[i].usage =
          IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE;
      fam[i].requirements |= IREE_HAL_POOL_ACCESS_REQUIRE_UNCACHED;
      fam[i].atomics.queue = i == owner_index ? owner_need : peer_need;
    }
    iree_hal_pool_scope_t scope = {};
    scope.family_count = 2;
    scope.families = fam;
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.placement = PlacementFor(owner_index);
    options.trace_name = IREE_SV("peer.cb.flags.vram");
    iree_hal_pool_t* pool = nullptr;
    IREE_RETURN_IF_ERROR(iree_hal_slab_pool_create(
        group_, scope, &options, iree_allocator_system(), &pool));
    pools_.push_back(pool);
    *out_pool = pool;
    return iree_ok_status();
  };
  iree_hal_pool_t* vram_pool0 = nullptr;
  iree_hal_pool_t* vram_pool1 = nullptr;
  {
    iree_status_t st = CreateVramFlagPool(0, &vram_pool0);
    ReportShort("CB: VRAM flag pool owner dev0", st);
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
      GTEST_SKIP() << "no local-VRAM flag pool on dev0";
    }
    st = CreateVramFlagPool(1, &vram_pool1);
    ReportShort("CB: VRAM flag pool owner dev1", st);
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
      GTEST_SKIP() << "no local-VRAM flag pool on dev1";
    }
  }
  iree_hal_pool_t* sys_pool = nullptr;
  {
    iree_hal_atomic_operation_capabilities_t need = {};
    need.device_scope_32 = kWaitStore;
    need.system_scope_32 = kWaitStore;
    iree_hal_pool_family_access_t fam[2] = {};
    for (int i = 0; i < 2; ++i) {
      fam[i].family = families_[i];
      fam[i].usage =
          IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE;
      fam[i].atomics.queue = need;
    }
    iree_hal_pool_scope_t scope = {};
    scope.family_count = 2;
    scope.families = fam;
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.placement =
        iree_hal_pool_placement_t{IREE_HAL_POOL_PLACEMENT_AUTOMATIC, 0};
    options.trace_name = IREE_SV("peer.cb.flags.sys");
    iree_status_t st = iree_hal_slab_pool_create(
        group_, scope, &options, iree_allocator_system(), &sys_pool);
    ReportShort("CB: SYSTEM flag pool (2 fam, AUTO)", st);
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
      sys_pool = nullptr;
    } else {
      pools_.push_back(sys_pool);
    }
  }
  auto AllocFlags = [&](iree_hal_pool_t* pool) -> iree_hal_buffer_t* {
    iree_hal_buffer_t* buffer = nullptr;
    IREE_EXPECT_OK(iree_hal_pool_allocate_buffer(
        pool,
        iree_hal_make_pool_reservation_request(kFlagBufferSize, kFlagStride),
        iree_infinite_timeout(), &buffer));
    if (buffer) buffers_.push_back(buffer);
    return buffer;
  };
  iree_hal_buffer_t* vflag0 = AllocFlags(vram_pool0);
  iree_hal_buffer_t* vflag1 = AllocFlags(vram_pool1);
  iree_hal_buffer_t* sflags = sys_pool ? AllocFlags(sys_pool) : nullptr;
  ASSERT_NE(vflag0, nullptr);
  ASSERT_NE(vflag1, nullptr);

  // Payload release before the flag becomes visible: an SDMA engine and a
  // shader are different agents with no implied ordering, so the copy's writes
  // must reach the system domain before the store publishes the flag.
  const iree_hal_barrier_t release = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_TRANSFER,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_ATOMIC,
      .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
  };

  // Records one side's wait/copy/store triple for one sense value.
  auto Record = [&](int device_index, iree_hal_buffer_t* wait_flags,
                    iree_device_size_t wait_offset, uint32_t wait_value,
                    iree_hal_buffer_t* source, iree_hal_buffer_t* target,
                    iree_hal_buffer_t* store_flags,
                    iree_device_size_t store_offset, uint32_t store_value,
                    bool system_scope_wait,
                    iree_hal_command_buffer_t** out_cb) -> iree_status_t {
    *out_cb = nullptr;
    iree_hal_command_buffer_t* cb = nullptr;
    IREE_RETURN_IF_ERROR(iree_hal_command_buffer_create(
        families_[device_index], IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
        IREE_HAL_COMMAND_CATEGORY_ANY, /*binding_capacity=*/0, &cb));
    iree_hal_atomic_wait_params_t wait = {};
    wait.value = wait_value;
    wait.mask = UINT64_C(0xFFFFFFFF);
    wait.flags = IREE_HAL_ATOMIC_FLAG_ACQUIRE |
                 (system_scope_wait ? IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE : 0u);
    wait.width = IREE_HAL_ATOMIC_WIDTH_32;
    wait.condition = IREE_HAL_ATOMIC_WAIT_CONDITION_EQUAL;
    iree_hal_atomic_store_params_t store = {};
    store.value = store_value;
    store.flags =
        IREE_HAL_ATOMIC_FLAG_RELEASE | IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE;
    store.width = IREE_HAL_ATOMIC_WIDTH_32;
    iree_status_t status = iree_hal_command_buffer_begin(cb);
    if (iree_status_is_ok(status)) {
      status = iree_hal_command_buffer_atomic_wait(
          cb, /*source_stage_mask=*/0,
          IREE_HAL_EXECUTION_STAGE_TRANSFER,
          iree_hal_make_buffer_ref(wait_flags, wait_offset, 4), wait);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_command_buffer_copy_buffer_linear(
          cb, iree_hal_make_buffer_ref(source, 0, kBytes),
          iree_hal_make_buffer_ref(target, 0, kBytes),
          IREE_HAL_COPY_FLAG_NONE);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_command_buffer_barrier(cb, &release);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_command_buffer_atomic_store(
          cb, IREE_HAL_EXECUTION_STAGE_TRANSFER, /*target_stage_mask=*/0,
          iree_hal_make_buffer_ref(store_flags, store_offset, 4), store);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_command_buffer_end(cb);
    }
    if (!iree_status_is_ok(status)) {
      iree_hal_command_buffer_release(cb);
      return status;
    }
    *out_cb = cb;
    return iree_ok_status();
  };

  iree_hal_semaphore_t* sem0 = nullptr;
  iree_hal_semaphore_t* sem1 = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(devices_[0],
                                           IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
                                           0, IREE_HAL_SEMAPHORE_FLAG_NONE,
                                           &sem0));
  IREE_ASSERT_OK(iree_hal_semaphore_create(devices_[1],
                                           IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
                                           0, IREE_HAL_SEMAPHORE_FLAG_NONE,
                                           &sem1));
  uint64_t v0 = 0, v1 = 0;

  struct Placement {
    const char* label;
    bool local_vram;
  };
  const Placement kPlacements[] = {
      {"CB, flags in each waiter's own uncached VRAM", true},
      {"CB, flags in AUTOMATIC (host) storage", false},
  };
  constexpr int kDepths[] = {2, 24, 48};
  constexpr int kIters = 120;
  constexpr int kWarmup = 20;

  fprintf(stderr,
          "\n[cb] ==== ONE SUBMISSION PER SIDE, payload %llu B (host wall "
          "clock, ns) ====\n",
          (unsigned long long)kBytes);
  for (const Placement& p : kPlacements) {
    if (!p.local_vram && !sflags) {
      fprintf(stderr, "[cb] --- %s --- SKIPPED (no system flag pool)\n",
              p.label);
      continue;
    }
    iree_hal_buffer_t* fwd_flags = p.local_vram ? vflag1 : sflags;
    iree_hal_buffer_t* back_flags = p.local_vram ? vflag0 : sflags;
    // Flags live on the waiter's device, so each is zeroed from that device.
    const uint32_t one = 1u;
    IREE_ASSERT_OK(iree_hal_queue_fill_linear(
        queues_[p.local_vram ? 1 : 0], iree_hal_semaphore_list_t{0, nullptr,
                                                                 nullptr},
        iree_hal_semaphore_list_t{0, nullptr, nullptr}, fwd_flags, kFwdOff,
        sizeof(one), &one, sizeof(one), nullptr, IREE_HAL_FILL_FLAG_NONE));
    const uint32_t zero = 0u;
    IREE_ASSERT_OK(iree_hal_queue_fill_linear(
        queues_[0], iree_hal_semaphore_list_t{0, nullptr, nullptr},
        iree_hal_semaphore_list_t{0, nullptr, nullptr}, back_flags, kBackOff,
        sizeof(zero), &zero, sizeof(zero), nullptr, IREE_HAL_FILL_FLAG_NONE));
    IREE_ASSERT_OK(iree_hal_queue_flush(queues_[0]));
    IREE_ASSERT_OK(iree_hal_queue_flush(queues_[1]));
    IREE_ASSERT_OK(Fill(0, a, 0x5A5A5A5Au, kBytes));
    IREE_ASSERT_OK(Fill(0, c, 0u, kBytes));

    iree_hal_command_buffer_t* cb0[2] = {nullptr, nullptr};
    iree_hal_command_buffer_t* cb1[2] = {nullptr, nullptr};
    bool recorded = true;
    for (uint32_t sense = 0; sense < 2 && recorded; ++sense) {
      iree_status_t st =
          Record(0, back_flags, kBackOff, sense, a, mid, fwd_flags, kFwdOff,
                 sense, !p.local_vram, &cb0[sense]);
      if (!iree_status_is_ok(st)) {
        ReportShort("CB record dev0 (wait back, copy a->mid, store fwd)", st);
        iree_status_ignore(st);
        recorded = false;
        break;
      }
      st = Record(1, fwd_flags, kFwdOff, sense, mid, c, back_flags, kBackOff,
                  1u - sense, !p.local_vram, &cb1[sense]);
      if (!iree_status_is_ok(st)) {
        ReportShort("CB record dev1 (wait fwd, copy mid->c, store back)", st);
        iree_status_ignore(st);
        recorded = false;
        break;
      }
    }
    if (!recorded) {
      for (int i = 0; i < 2; ++i) {
        if (cb0[i]) iree_hal_command_buffer_release(cb0[i]);
        if (cb1[i]) iree_hal_command_buffer_release(cb1[i]);
      }
      fprintf(stderr, "[cb] --- %s --- NOT EXPRESSIBLE\n", p.label);
      continue;
    }

    // |out_submitted| receives the host clock after the last submission
    // returns, so the device-side residue can be separated from the host cost
    // of issuing the chain.
    auto RunChain = [&](int depth, iree_time_t* out_submitted) -> iree_status_t {
      for (int k = 0; k < depth; ++k) {
        const uint32_t sense = (uint32_t)(k & 1);
        const uint64_t prev0 = v0;
        uint64_t next0 = ++v0;
        const iree_hal_semaphore_list_t wait0 = {k ? 1u : 0u, &sem0,
                                                 (uint64_t*)&prev0};
        const iree_hal_semaphore_list_t sig0 = {1, &sem0, &next0};
        IREE_RETURN_IF_ERROR(iree_hal_queue_execute(
            q0, wait0, sig0, cb0[sense], iree_hal_buffer_binding_table_empty(),
            IREE_HAL_QUEUE_EXECUTE_FLAG_NONE));
        const uint64_t prev1 = v1;
        uint64_t next1 = ++v1;
        const iree_hal_semaphore_list_t wait1 = {k ? 1u : 0u, &sem1,
                                                 (uint64_t*)&prev1};
        const iree_hal_semaphore_list_t sig1 = {1, &sem1, &next1};
        IREE_RETURN_IF_ERROR(iree_hal_queue_execute(
            q1, wait1, sig1, cb1[sense], iree_hal_buffer_binding_table_empty(),
            IREE_HAL_QUEUE_EXECUTE_FLAG_NONE));
      }
      if (out_submitted) *out_submitted = iree_time_now();
      const iree_hal_semaphore_list_t final_wait = {1, &sem1, &v1};
      return iree_hal_semaphore_list_wait(final_wait,
                                          iree_make_timeout_ms(30000),
                                          IREE_ASYNC_WAIT_FLAG_NONE);
    };

    // Correctness: one even chain, then the payload must be the fresh pattern.
    {
      const uint32_t pattern = 0xC0FFEE00u;
      IREE_ASSERT_OK(Fill(0, a, pattern, kBytes));
      iree_status_t st = RunChain(2, nullptr);
      if (!iree_status_is_ok(st)) {
        ReportShort("CB chain depth 2", st);
        iree_status_ignore(st);
        fprintf(stderr, "[cb] --- %s --- CHAIN FAILED\n", p.label);
        for (int i = 0; i < 2; ++i) {
          iree_hal_command_buffer_release(cb0[i]);
          iree_hal_command_buffer_release(cb1[i]);
        }
        continue;
      }
      std::vector<uint32_t> rb(kBytes / 4, 0);
      IREE_ASSERT_OK(Download(0, c, rb.data(), kBytes));
      size_t bad = 0;
      for (uint32_t w : rb) {
        if (w != pattern) ++bad;
      }
      // Download always reads from offset zero, so pull both flag pages and
      // index them rather than passing an offset that would be ignored.
      std::vector<uint32_t> fwd_page(kFlagStride / 4 + 1, 0);
      std::vector<uint32_t> back_page(kFlagStride / 4 + 1, 0);
      IREE_ASSERT_OK(Download(p.local_vram ? 1 : 0, fwd_flags, fwd_page.data(),
                              kFlagStride + 4));
      IREE_ASSERT_OK(
          Download(0, back_flags, back_page.data(), kFlagStride + 4));
      const uint32_t words[2] = {fwd_page[kFwdOff / 4],
                                 back_page[kBackOff / 4]};
      fprintf(stderr,
              "[cb] %s: depth-2 chain payload wrong words=%zu/%zu, "
              "fwd=%u back=%u (expected 1 and 0)\n",
              p.label, bad, rb.size(), words[0], words[1]);
      EXPECT_EQ(bad, 0u);
      EXPECT_EQ(words[0], 1u);
      EXPECT_EQ(words[1], 0u);
    }

    fprintf(stderr, "[cb] --- %s (2 submissions/exchange) --- load=%.2f\n",
            p.label, LoadAverage());
    fprintf(stderr, "[cb] %6s | %12s %12s %12s %12s | %10s %10s\n", "depth",
            "total med", "total min", "total max", "total p90", "per-xchg",
            "submit/x");
    for (int depth : kDepths) {
      std::vector<int64_t> samples;
      std::vector<int64_t> submit_samples;
      iree_status_t failure = iree_ok_status();
      for (int rep = 0; rep < kWarmup + kIters; ++rep) {
        iree_time_t submitted = 0;
        const iree_time_t t0 = iree_time_now();
        failure = RunChain(depth, &submitted);
        if (!iree_status_is_ok(failure)) break;
        const iree_time_t t1 = iree_time_now();
        if (rep >= kWarmup) {
          samples.push_back((int64_t)(t1 - t0));
          submit_samples.push_back((int64_t)(submitted - t0));
        }
      }
      if (!iree_status_is_ok(failure)) {
        ReportShort(p.label, failure);
        iree_status_ignore(failure);
        fprintf(stderr, "[cb] %6d | FAILED\n", depth);
        fflush(stderr);
        break;
      }
      const Stats st = Summarize(samples);
      const Stats sub = Summarize(submit_samples);
      fprintf(stderr,
              "[cb] %6d | %12.0f %12.0f %12.0f %12.0f | %10.0f %10.0f\n", depth,
              st.median_ns, st.min_ns, st.max_ns, st.p90_ns,
              st.median_ns / (double)depth, sub.median_ns / (double)depth);
      fprintf(stderr, "[cb-csv] %s,%d,%d,%.0f,%.0f,%.0f,%.0f,%.0f,%.2f\n",
              p.label, depth, st.n, st.median_ns, st.min_ns, st.max_ns,
              st.p90_ns, sub.median_ns, LoadAverage());
      fflush(stderr);
    }
    for (int i = 0; i < 2; ++i) {
      iree_hal_command_buffer_release(cb0[i]);
      iree_hal_command_buffer_release(cb1[i]);
    }
  }
  fprintf(stderr, "[cb] final load average: %.2f\n", LoadAverage());
  fprintf(stderr, "[cb] ==== END ====\n");
  iree_hal_semaphore_release(sem0);
  iree_hal_semaphore_release(sem1);
}


// ===========================================================================
// DIRECT PEER LOAD (THROWAWAY)
//
// Step 1/2 of the peer-load investigation: can a dispatch on device 0 load
// from an allocation placed on device 1 and write the result into device 0's
// own memory, and which pool capabilities does that need? The payload is
// written from the OWNER device with a fresh pattern on every round, so stale
// or zero data cannot pass as a success.
// ===========================================================================
TEST_F(PeerBandwidthBenchmark, PeerLoadProbe) {
  ASSERT_NO_FATAL_FAILURE(SetUpCompute());
  for (int i = 0; i < 2; ++i) {
    ASSERT_NO_FATAL_FAILURE(LoadPeerRead(i));
  }

  // The chain cases need a family that both dispatches and performs
  // device-side atomics, so print the whole table once.
  for (int d = 0; d < 2; ++d) {
    const auto* spec =
        iree_hal_device_spec_queues(iree_hal_device_spec(devices_[d]));
    for (iree_host_size_t i = 0; i < spec->family_count; ++i) {
      fprintf(stderr, "[pl] dev%d family %zu roles=0x%x provisioned=%u\n", d,
              (size_t)i, spec->families[i].role_flags,
              spec->families[i].provisioned_queue_count);
    }
  }

  constexpr iree_device_size_t kBytes = 9216u;
  constexpr iree_device_size_t kAllocBytes = 64u * 1024u;

  auto AllocSmall = [&](iree_hal_pool_t* pool) -> iree_hal_buffer_t* {
    iree_hal_buffer_t* buffer = nullptr;
    iree_status_t st = iree_hal_pool_allocate_buffer(
        pool, iree_hal_make_pool_reservation_request(kAllocBytes, 4096),
        iree_infinite_timeout(), &buffer);
    if (!iree_status_is_ok(st)) {
      ReportShort("  allocate_buffer", st);
      iree_status_ignore(st);
      return nullptr;
    }
    buffers_.push_back(buffer);
    return buffer;
  };

  // One dispatch on dev0: read |src|, write |dst|, host-observed completion.
  auto RunPeerRead = [&](iree_hal_buffer_t* src, iree_hal_buffer_t* dst,
                         int32_t trips) -> iree_status_t {
    uint64_t payload = ++compute_counters_[0];
    const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
    const iree_hal_semaphore_list_t signal = {1, &compute_semaphores_[0],
                                              &payload};
    IREE_RETURN_IF_ERROR(
        EnqueuePeerRead(0, none, signal, src, dst, kBytes, trips));
    return iree_hal_semaphore_list_wait(signal, iree_make_timeout_ms(30000),
                                        IREE_ASYNC_WAIT_FLAG_NONE);
  };

  struct Cell {
    const char* label;
    int source_owner;  // device the SOURCE buffer is placed on, -1 = AUTOMATIC
    bool uncached;
  };
  const Cell kCells[] = {
      {"CONTROL source REQUIRED(dev0) local, cached", 0, false},
      {"PEER    source REQUIRED(dev1), cached", 1, false},
      {"PEER    source REQUIRED(dev1), UNCACHED", 1, true},
      {"PEER    source AUTOMATIC, cached", -1, false},
      {"PEER    source AUTOMATIC, UNCACHED", -1, true},
  };

  fprintf(stderr, "\n[pl] ==== DIRECT PEER LOAD PROBE (dispatch on dev0) ====\n");
  for (const Cell& c : kCells) {
    fprintf(stderr, "[pl] --- %s ---\n", c.label);
    iree_hal_pool_t* source_pool = nullptr;
    iree_status_t st =
        CreatePeerPool(c.source_owner, c.uncached, "peer.load.src",
                       &source_pool);
    ReportShort("  source pool create", st);
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
      fprintf(stderr, "[pl] RESULT %s: POOL REFUSED\n", c.label);
      continue;
    }
    iree_hal_pool_t* target_pool = nullptr;
    st = CreatePeerPool(0, c.uncached, "peer.load.dst", &target_pool);
    ReportShort("  target pool create (dev0)", st);
    if (!iree_status_is_ok(st)) {
      iree_status_ignore(st);
      fprintf(stderr, "[pl] RESULT %s: TARGET POOL REFUSED\n", c.label);
      continue;
    }
    iree_hal_buffer_t* source = AllocSmall(source_pool);
    iree_hal_buffer_t* target = AllocSmall(target_pool);
    if (!source || !target) {
      fprintf(stderr, "[pl] RESULT %s: ALLOCATION REFUSED\n", c.label);
      continue;
    }

    // Two rounds with distinct patterns written by the SOURCE OWNER device.
    const int owner_queue = c.source_owner < 0 ? 1 : c.source_owner;
    const uint32_t kPatterns[2] = {0xA5110001u, 0x5E2D0002u};
    bool ok = true;
    for (int round = 0; round < 2 && ok; ++round) {
      const uint32_t pattern = kPatterns[round];
      st = Fill(owner_queue, source, pattern, kBytes);
      ReportShort("  fill source from owner", st);
      if (!iree_status_is_ok(st)) {
        iree_status_ignore(st);
        ok = false;
        break;
      }
      st = Fill(0, target, 0xDEADBEEFu, kBytes);
      if (!iree_status_is_ok(st)) {
        ReportShort("  poison target", st);
        iree_status_ignore(st);
        ok = false;
        break;
      }
      st = RunPeerRead(source, target, /*trips=*/0);
      ReportShort("  dispatch dev0 reads source", st);
      if (!iree_status_is_ok(st)) {
        iree_status_ignore(st);
        ok = false;
        break;
      }
      std::vector<uint32_t> rb(kBytes / 4, 0);
      st = Download(0, target, rb.data(), kBytes);
      if (!iree_status_is_ok(st)) {
        ReportShort("  download target", st);
        iree_status_ignore(st);
        ok = false;
        break;
      }
      size_t bad = 0;
      size_t poison = 0;
      uint32_t first_bad = 0;
      for (uint32_t w : rb) {
        if (w != pattern) {
          if (!bad) first_bad = w;
          ++bad;
          if (w == 0xDEADBEEFu) ++poison;
        }
      }
      fprintf(stderr,
              "[pl]   round %d pattern=0x%08x wrong=%zu/%zu (poison=%zu "
              "first_bad=0x%08x)\n",
              round, pattern, bad, rb.size(), poison, first_bad);
      if (bad) ok = false;
    }
    fprintf(stderr, "[pl] RESULT %s: %s\n", c.label,
            ok ? "PEER LOAD VERIFIED BYTE-EXACT" : "FAILED");
    EXPECT_TRUE(ok) << c.label;
  }
  // Residency proof: PLACEMENT_REQUIRED must consume the named device's VRAM
  // and nothing else, otherwise "peer load" would just be a host-memory read.
  auto VramUsed = [](const char* card) -> int64_t {
    char path[256];
    snprintf(path, sizeof(path),
             "/sys/class/drm/%s/device/mem_info_vram_used", card);
    FILE* f = fopen(path, "r");
    if (!f) return -1;
    long long value = -1;
    if (fscanf(f, "%lld", &value) != 1) value = -1;
    fclose(f);
    return (int64_t)value;
  };
  const char* kCards[2] = {"card0", "card2"};
  constexpr iree_device_size_t kBigBytes = 256u * 1024u * 1024u;
  fprintf(stderr, "[pl] --- VRAM residency of PLACEMENT_REQUIRED ---\n");
  // Slab pools keep their slabs for the pool's lifetime, so deltas are read
  // against the immediately preceding absolute sample and each step uses a
  // fresh pool. Steps run dev0, dev1, AUTOMATIC in that order.
  int64_t prev[2] = {VramUsed(kCards[0]), VramUsed(kCards[1])};
  fprintf(stderr, "[pl]   baseline: card0=%lld MiB card2=%lld MiB\n",
          (long long)(prev[0] / (1024 * 1024)),
          (long long)(prev[1] / (1024 * 1024)));
  const int kPlaceOrder[3] = {0, 1, -1};
  for (int pi = 0; pi < 3; ++pi) {
    const int place = kPlaceOrder[pi];
    const int64_t before[2] = {prev[0], prev[1]};
    iree_hal_pool_t* pool = nullptr;
    iree_status_t st =
        CreatePeerPool(place, /*uncached=*/false, "peer.load.residency", &pool);
    if (!iree_status_is_ok(st)) {
      ReportShort("  residency pool", st);
      iree_status_ignore(st);
      continue;
    }
    iree_hal_buffer_t* buffer = nullptr;
    st = iree_hal_pool_allocate_buffer(
        pool, iree_hal_make_pool_reservation_request(kBigBytes, 4096),
        iree_infinite_timeout(), &buffer);
    if (!iree_status_is_ok(st)) {
      ReportShort("  residency allocate", st);
      iree_status_ignore(st);
      continue;
    }
    // Touch it so lazily committed pages are real.
    IREE_EXPECT_OK(Fill(place < 0 ? 0 : place, buffer, 0x12345678u, kBigBytes));
    const int64_t after[2] = {VramUsed(kCards[0]), VramUsed(kCards[1])};
    fprintf(stderr,
            "[pl]   place=%-9s +256 MiB -> card0 %+lld MiB (abs %lld), "
            "card2 %+lld MiB (abs %lld)\n",
            place < 0 ? "AUTOMATIC" : (place == 0 ? "dev0" : "dev1"),
            (long long)((after[0] - before[0]) / (1024 * 1024)),
            (long long)(after[0] / (1024 * 1024)),
            (long long)((after[1] - before[1]) / (1024 * 1024)),
            (long long)(after[1] / (1024 * 1024)));
    prev[0] = after[0];
    prev[1] = after[1];
    buffers_.push_back(buffer);
  }
  fprintf(stderr, "[pl] final load average: %.2f\n", LoadAverage());
  fprintf(stderr, "[pl] ==== END DIRECT PEER LOAD PROBE ====\n");
}


// ===========================================================================
// PEER-LOAD EXCHANGE CHAIN (THROWAWAY)
//
// Step 3/4. Identical chain shape to CommandBufferExchange -- one submission
// per side, device-side flag handshake, N exchanges deep -- but the copy is
// replaced by a DISPATCH that loads the peer's buffer and writes the result
// into local memory:
//
//   dev0: atomic_wait(back) -> dispatch(read dev1's src, write dev0's dst)
//         -> release barrier -> atomic_store(fwd)
//   dev1: atomic_wait(fwd)  -> dispatch(read dev0's src, write dev1's dst)
//         -> release barrier -> atomic_store(back)
//
// A LOCAL-source control runs the same shape with each side reading its own
// memory, so the marginal cost of crossing PCIe inside the kernel is the
// difference between the two rows. |trips| adds dependent arithmetic between
// the load and the store: if the peer load's latency hides under real work,
// the peer and local rows converge as trips grows.
// ===========================================================================
TEST_F(PeerBandwidthBenchmark, PeerLoadExchange) {
  ASSERT_NO_FATAL_FAILURE(SetUpCompute());
  for (int i = 0; i < 2; ++i) {
    ASSERT_NO_FATAL_FAILURE(LoadPeerRead(i));
  }
  // The single provisioned family carries DISPATCH, TRANSFER and ATOMIC on
  // this part, so one command buffer can hold the whole triple.
  ASSERT_EQ(dispatch_families_[0], families_[0]);
  ASSERT_EQ(dispatch_families_[1], families_[1]);

  constexpr iree_device_size_t kFlagStride = 4096u;
  constexpr iree_device_size_t kFlagBufferSize = 64u * 1024u;
  constexpr iree_device_size_t kFwdOff = 0u;
  constexpr iree_device_size_t kBackOff = kFlagStride;
  constexpr iree_device_size_t kPayloadBytes = 64u * 1024u;

  const iree_hal_atomic_operation_flags_t kWaitStore =
      IREE_HAL_ATOMIC_OPERATION_FLAG_WAIT |
      IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;

  // Uncached local-VRAM flag pool, exactly the CommandBufferExchange recipe.
  auto CreateVramFlagPool = [&](int owner_index,
                                iree_hal_pool_t** out_pool) -> iree_status_t {
    *out_pool = nullptr;
    iree_hal_atomic_operation_capabilities_t owner_need = {};
    owner_need.device_scope_32 = kWaitStore;
    iree_hal_atomic_operation_capabilities_t peer_need = {};
    peer_need.system_scope_32 = IREE_HAL_ATOMIC_OPERATION_FLAG_STORE;
    iree_hal_pool_family_access_t fam[2] = {};
    for (int i = 0; i < 2; ++i) {
      fam[i].family = families_[i];
      fam[i].usage =
          IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE;
      fam[i].requirements |= IREE_HAL_POOL_ACCESS_REQUIRE_UNCACHED;
      fam[i].atomics.queue = i == owner_index ? owner_need : peer_need;
    }
    iree_hal_pool_scope_t scope = {};
    scope.family_count = 2;
    scope.families = fam;
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    options.placement = PlacementFor(owner_index);
    options.trace_name = IREE_SV("peer.pl.flags.vram");
    iree_hal_pool_t* pool = nullptr;
    IREE_RETURN_IF_ERROR(iree_hal_slab_pool_create(
        group_, scope, &options, iree_allocator_system(), &pool));
    pools_.push_back(pool);
    *out_pool = pool;
    return iree_ok_status();
  };
  iree_hal_pool_t* vram_pool0 = nullptr;
  iree_hal_pool_t* vram_pool1 = nullptr;
  IREE_ASSERT_OK(CreateVramFlagPool(0, &vram_pool0));
  IREE_ASSERT_OK(CreateVramFlagPool(1, &vram_pool1));
  auto AllocFlags = [&](iree_hal_pool_t* pool) -> iree_hal_buffer_t* {
    iree_hal_buffer_t* buffer = nullptr;
    IREE_EXPECT_OK(iree_hal_pool_allocate_buffer(
        pool,
        iree_hal_make_pool_reservation_request(kFlagBufferSize, kFlagStride),
        iree_infinite_timeout(), &buffer));
    if (buffer) buffers_.push_back(buffer);
    return buffer;
  };
  iree_hal_buffer_t* vflag0 = AllocFlags(vram_pool0);
  iree_hal_buffer_t* vflag1 = AllocFlags(vram_pool1);
  ASSERT_NE(vflag0, nullptr);
  ASSERT_NE(vflag1, nullptr);

  // Payload buffers: one source and one destination placed on each device, in
  // both a cached and an uncached pool.
  struct PayloadSet {
    const char* label;
    iree_hal_buffer_t* src[2];
    iree_hal_buffer_t* dst[2];
    bool valid;
  };
  PayloadSet sets[2] = {{"cached payload", {}, {}, false},
                        {"UNCACHED payload", {}, {}, false}};
  for (int u = 0; u < 2; ++u) {
    bool ok = true;
    for (int d = 0; d < 2 && ok; ++d) {
      iree_hal_pool_t* pool = nullptr;
      iree_status_t st =
          CreatePeerPool(d, /*uncached=*/u == 1, "peer.pl.payload", &pool);
      ReportShort(sets[u].label, st);
      if (!iree_status_is_ok(st)) {
        iree_status_ignore(st);
        ok = false;
        break;
      }
      for (int which = 0; which < 2 && ok; ++which) {
        iree_hal_buffer_t* buffer = nullptr;
        st = iree_hal_pool_allocate_buffer(
            pool, iree_hal_make_pool_reservation_request(kPayloadBytes, 4096),
            iree_infinite_timeout(), &buffer);
        if (!iree_status_is_ok(st)) {
          ReportShort("  payload allocate", st);
          iree_status_ignore(st);
          ok = false;
          break;
        }
        buffers_.push_back(buffer);
        if (which == 0) {
          sets[u].src[d] = buffer;
        } else {
          sets[u].dst[d] = buffer;
        }
      }
    }
    sets[u].valid = ok;
  }
  ASSERT_TRUE(sets[0].valid);

  const iree_hal_execution_stage_t kWorkStages =
      IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_TRANSFER |
      IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS;
  const iree_hal_barrier_t release = {
      .source_stage_mask = kWorkStages,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_ATOMIC,
      .flags = IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
  };

  // One side's wait / peer-read dispatch / release / store triple.
  auto Record = [&](int device_index, iree_hal_buffer_t* wait_flags,
                    iree_device_size_t wait_offset, uint32_t wait_value,
                    iree_hal_buffer_t* source, iree_hal_buffer_t* target,
                    iree_device_size_t bytes, int32_t trips, bool wide,
                    iree_hal_buffer_t* store_flags,
                    iree_device_size_t store_offset, uint32_t store_value,
                    iree_hal_command_buffer_t** out_cb) -> iree_status_t {
    *out_cb = nullptr;
    iree_hal_command_buffer_t* cb = nullptr;
    IREE_RETURN_IF_ERROR(iree_hal_command_buffer_create(
        families_[device_index], IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
        IREE_HAL_COMMAND_CATEGORY_ANY, /*binding_capacity=*/0, &cb));
    iree_hal_atomic_wait_params_t wait = {};
    wait.value = wait_value;
    wait.mask = UINT64_C(0xFFFFFFFF);
    wait.flags = IREE_HAL_ATOMIC_FLAG_ACQUIRE;
    wait.width = IREE_HAL_ATOMIC_WIDTH_32;
    wait.condition = IREE_HAL_ATOMIC_WAIT_CONDITION_EQUAL;
    iree_hal_atomic_store_params_t store = {};
    store.value = store_value;
    store.flags =
        IREE_HAL_ATOMIC_FLAG_RELEASE | IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE;
    store.width = IREE_HAL_ATOMIC_WIDTH_32;
    // The wide entry point counts 16-byte vectors, the scalar one words.
    const PeerReadConstants constants = {
        (int32_t)(bytes / (wide ? 16 : 4)), trips};
    const iree_hal_buffer_ref_t refs[2] = {
        iree_hal_make_buffer_ref(source, 0, bytes),
        iree_hal_make_buffer_ref(target, 0, bytes)};
    const iree_hal_buffer_ref_list_t bindings = {2, refs};
    iree_status_t status = iree_hal_command_buffer_begin(cb);
    if (iree_status_is_ok(status)) {
      status = iree_hal_command_buffer_atomic_wait(
          cb, /*source_stage_mask=*/0, kWorkStages,
          iree_hal_make_buffer_ref(wait_flags, wait_offset, 4), wait);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_command_buffer_dispatch(
          cb, peer_executables_[device_index],
          wide ? peer_v4_functions_[device_index]
               : peer_functions_[device_index],
          PeerReadConfig(),
          iree_make_const_byte_span(&constants, sizeof(constants)), bindings,
          IREE_HAL_DISPATCH_FLAG_NONE);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_command_buffer_barrier(cb, &release);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_command_buffer_atomic_store(
          cb, kWorkStages, /*target_stage_mask=*/0,
          iree_hal_make_buffer_ref(store_flags, store_offset, 4), store);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_command_buffer_end(cb);
    }
    if (!iree_status_is_ok(status)) {
      iree_hal_command_buffer_release(cb);
      return status;
    }
    *out_cb = cb;
    return iree_ok_status();
  };

  iree_hal_semaphore_t* sem0 = nullptr;
  iree_hal_semaphore_t* sem1 = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      devices_[0], IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_NONE, &sem0));
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      devices_[1], IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_NONE, &sem1));
  uint64_t v0 = 0, v1 = 0;

  // A wedged chain parks queue 0 of each family on an unsatisfiable atomic
  // wait forever. Queue 1 of the same family is an independent hardware queue,
  // so it stays live and lets the host read the flag words at the moment of
  // the wedge -- the single data point that separates a lost store from a
  // wait that cannot observe a store that did land.
  iree_hal_queue_t* diag_queues[2] = {nullptr, nullptr};
  iree_hal_semaphore_t* diag_sem[2] = {nullptr, nullptr};
  uint64_t diag_counter[2] = {0, 0};
  for (int i = 0; i < 2; ++i) {
    ASSERT_GE(provisioned_[i], 2u) << "need a spare queue for diagnostics";
    diag_queues[i] =
        iree_hal_device_queue(devices_[i], family_ordinals_[i], 1);
    ASSERT_NE(diag_queues[i], nullptr);
    IREE_ASSERT_OK(iree_hal_semaphore_create(
        devices_[i], IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
        IREE_HAL_SEMAPHORE_FLAG_NONE, &diag_sem[i]));
  }
  auto ReadFlag = [&](int device_index, iree_hal_buffer_t* flags,
                      iree_device_size_t offset,
                      uint32_t* out_value) -> iree_status_t {
    *out_value = 0xDEADDEADu;
    const uint64_t payload = ++diag_counter[device_index];
    const iree_hal_semaphore_list_t signal = {1, &diag_sem[device_index],
                                              (uint64_t*)&payload};
    const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
    IREE_RETURN_IF_ERROR(iree_hal_queue_download_linear(
        diag_queues[device_index], none, signal, flags, offset, out_value, 4,
        nullptr));
    return iree_hal_semaphore_list_wait(signal, iree_make_timeout_ms(2000),
                                        IREE_ASYNC_WAIT_FLAG_NONE);
  };

  struct Case {
    bool peer;     // read the other device's buffer
    int uncached;  // index into |sets|
    iree_device_size_t bytes;
    int32_t trips;
    bool wide;  // 16-byte vector loads instead of 4-byte words
  };
  std::vector<Case> cases;
  // Wide-load rows first: a failed chain abandons the sweep, and these are
  // the rows that decide whether a peer load can carry the payload at all.
  const char* sweep = getenv("PE_SWEEP");
  if (sweep && strcmp(sweep, "trips") == 0) {
    // The second reported failure: uncached payload with a long arithmetic
    // chain, against the cached control at the same trip counts.
    const int32_t kTrips[] = {0, 64, 256, 1024};
    for (int u = 1; u >= 0; --u) {
      for (int32_t trips : kTrips) {
        cases.push_back({true, u, 4608u, trips, false});
      }
    }
  } else if (sweep && strcmp(sweep, "trips256") == 0) {
    // The single reported DEADLINE_EXCEEDED cell, isolated.
    cases.push_back({true, 1, 4608u, 256, false});
  } else if (sweep && strcmp(sweep, "quick") == 0) {
    cases.push_back({false, 0, 9216u, 0, true});
    cases.push_back({true, 0, 9216u, 0, true});
  } else {
    // Proof matrix: both payload sizes, both load widths, local and peer.
    const iree_device_size_t kSizes2[] = {4608u, 9216u};
    for (iree_device_size_t bytes : kSizes2) {
      for (int wide = 1; wide >= 0; --wide) {
        cases.push_back({false, 0, bytes, 0, wide != 0});
        cases.push_back({true, 0, bytes, 0, wide != 0});
      }
    }
  }
  // Even depths only: the two-sense flag ring restores its primed state every
  // two exchanges, so an odd chain would leave the next repetition's wait
  // unsatisfiable. The baseline CommandBufferExchange uses the same depths.
  constexpr int kDepths[] = {2, 24, 48};
  constexpr int kIters = 120;
  constexpr int kWarmup = 20;

  fprintf(stderr,
          "\n[pe] ==== PEER-LOAD EXCHANGE (one submission per side, host wall "
          "clock, ns) ====\n");
  fprintf(stderr, "[pe] start load average: %.2f\n", LoadAverage());
  bool abandoned = false;
  for (const Case& cs : cases) {
    if (abandoned) {
      fprintf(stderr, "[pe] remaining cases SKIPPED after a failed chain\n");
      break;
    }
    if (!sets[cs.uncached].valid) continue;
    char label[160];
    snprintf(label, sizeof(label), "%s src, %s, %llu B, %s, trips=%d",
             cs.peer ? "PEER" : "local", sets[cs.uncached].label,
             (unsigned long long)cs.bytes, cs.wide ? "16B/lane" : " 4B/lane",
             (int)cs.trips);

    // dev0 reads dev1's source (peer) or its own (local); dev1 mirrors it.
    iree_hal_buffer_t* src_for0 =
        cs.peer ? sets[cs.uncached].src[1] : sets[cs.uncached].src[0];
    iree_hal_buffer_t* src_for1 =
        cs.peer ? sets[cs.uncached].src[0] : sets[cs.uncached].src[1];

    iree_hal_command_buffer_t* cb0[2] = {nullptr, nullptr};
    iree_hal_command_buffer_t* cb1[2] = {nullptr, nullptr};
    bool recorded = true;
    for (uint32_t sense = 0; sense < 2 && recorded; ++sense) {
      iree_status_t st =
          Record(0, vflag0, kBackOff, sense, src_for0,
                 sets[cs.uncached].dst[0], cs.bytes, cs.trips, cs.wide, vflag1,
                 kFwdOff, sense, &cb0[sense]);
      if (!iree_status_is_ok(st)) {
        ReportShort("PE record dev0", st);
        iree_status_ignore(st);
        recorded = false;
        break;
      }
      st = Record(1, vflag1, kFwdOff, sense, src_for1,
                  sets[cs.uncached].dst[1], cs.bytes, cs.trips, cs.wide,
                  vflag0, kBackOff, 1u - sense, &cb1[sense]);
      if (!iree_status_is_ok(st)) {
        ReportShort("PE record dev1", st);
        iree_status_ignore(st);
        recorded = false;
        break;
      }
    }
    if (!recorded) {
      for (int i = 0; i < 2; ++i) {
        if (cb0[i]) iree_hal_command_buffer_release(cb0[i]);
        if (cb1[i]) iree_hal_command_buffer_release(cb1[i]);
      }
      fprintf(stderr, "[pe] --- %s --- NOT EXPRESSIBLE\n", label);
      continue;
    }

    // Priming writes the two flag words from two DIFFERENT devices' queues.
    // The chain's first exchange is gated only on dev0's own back flag, so
    // dev0's first store of |fwd| can overtake dev1's priming fill of the same
    // word and be clobbered by it; dev1's exact-match wait is then permanently
    // unsatisfiable. Priming must COMPLETE on both devices before the chain is
    // submitted. |kSyncReset| false restores the racy form for diagnosis.
    const bool kSyncReset = !(getenv("PE_RESET") &&
                              strcmp(getenv("PE_RESET"), "race") == 0);
    const bool kResetEveryRep = getenv("PE_RESET_EVERY_REP") != nullptr;
    auto ResetFlags = [&]() {
      const uint32_t one = 1u;
      const uint32_t zero = 0u;
      const iree_hal_semaphore_list_t none = {0, nullptr, nullptr};
      uint64_t p1 = ++counters_[1];
      const iree_hal_semaphore_list_t sig1 = {1, &semaphores_[1], &p1};
      uint64_t p0 = ++counters_[0];
      const iree_hal_semaphore_list_t sig0 = {1, &semaphores_[0], &p0};
      IREE_ASSERT_OK(iree_hal_queue_fill_linear(
          queues_[1], none, kSyncReset ? sig1 : none, vflag1, kFwdOff,
          sizeof(one), &one, sizeof(one), nullptr, IREE_HAL_FILL_FLAG_NONE));
      IREE_ASSERT_OK(iree_hal_queue_fill_linear(
          queues_[0], none, kSyncReset ? sig0 : none, vflag0, kBackOff,
          sizeof(zero), &zero, sizeof(zero), nullptr,
          IREE_HAL_FILL_FLAG_NONE));
      IREE_ASSERT_OK(iree_hal_queue_flush(queues_[0]));
      IREE_ASSERT_OK(iree_hal_queue_flush(queues_[1]));
      if (kSyncReset) {
        IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
            sig1, iree_make_timeout_ms(5000), IREE_ASYNC_WAIT_FLAG_NONE));
        IREE_ASSERT_OK(iree_hal_semaphore_list_wait(
            sig0, iree_make_timeout_ms(5000), IREE_ASYNC_WAIT_FLAG_NONE));
      }
    };

    // Reports which side wedged, at which exchange index, what value its
    // atomic wait is parked on, and what the two flag words actually hold.
    auto DumpWedge = [&](int depth, uint64_t base0, uint64_t base1,
                         int rep_index) {
      uint64_t q0 = 0, q1 = 0;
      iree_status_ignore(iree_hal_semaphore_query(sem0, &q0));
      iree_status_ignore(iree_hal_semaphore_query(sem1, &q1));
      const int done0 = (int)(int64_t)(q0 - base0);
      const int done1 = (int)(int64_t)(q1 - base1);
      fprintf(stderr, "[wedge] rep=%d depth=%d\n", rep_index, depth);
      fprintf(stderr,
              "[wedge]   dev0 completed %d/%d; step %d is parked on "
              "back(vflag0[%u])==%u\n",
              done0, depth, done0, (unsigned)kBackOff,
              (unsigned)(done0 & 1));
      fprintf(stderr,
              "[wedge]   dev1 completed %d/%d; step %d is parked on "
              "fwd(vflag1[%u])==%u\n",
              done1, depth, done1, (unsigned)kFwdOff,
              (unsigned)(done1 & 1));
      for (int probe = 0; probe < 4; ++probe) {
        uint32_t back = 0, fwd = 0;
        iree_status_t sb = ReadFlag(0, vflag0, kBackOff, &back);
        iree_status_t sf = ReadFlag(1, vflag1, kFwdOff, &fwd);
        char b[32], f[32];
        if (iree_status_is_ok(sb)) {
          snprintf(b, sizeof(b), "%u", back);
        } else {
          snprintf(b, sizeof(b), "<err %d>", (int)iree_status_code(sb));
        }
        if (iree_status_is_ok(sf)) {
          snprintf(f, sizeof(f), "%u", fwd);
        } else {
          snprintf(f, sizeof(f), "<err %d>", (int)iree_status_code(sf));
        }
        iree_status_ignore(sb);
        iree_status_ignore(sf);
        fprintf(stderr, "[wedge]   probe %d: back=%s fwd=%s\n", probe, b, f);
      }
      fflush(stderr);
    };

    int rep_index = -1;
    auto RunChain = [&](int depth, iree_time_t* out_submitted) -> iree_status_t {
      const uint64_t base0 = v0;
      const uint64_t base1 = v1;
      for (int k = 0; k < depth; ++k) {
        const uint32_t sense = (uint32_t)(k & 1);
        const uint64_t prev0 = v0;
        uint64_t next0 = ++v0;
        const iree_hal_semaphore_list_t wait0 = {k ? 1u : 0u, &sem0,
                                                 (uint64_t*)&prev0};
        const iree_hal_semaphore_list_t sig0 = {1, &sem0, &next0};
        IREE_RETURN_IF_ERROR(iree_hal_queue_execute(
            queues_[0], wait0, sig0, cb0[sense],
            iree_hal_buffer_binding_table_empty(),
            IREE_HAL_QUEUE_EXECUTE_FLAG_NONE));
        const uint64_t prev1 = v1;
        uint64_t next1 = ++v1;
        const iree_hal_semaphore_list_t wait1 = {k ? 1u : 0u, &sem1,
                                                 (uint64_t*)&prev1};
        const iree_hal_semaphore_list_t sig1 = {1, &sem1, &next1};
        IREE_RETURN_IF_ERROR(iree_hal_queue_execute(
            queues_[1], wait1, sig1, cb1[sense],
            iree_hal_buffer_binding_table_empty(),
            IREE_HAL_QUEUE_EXECUTE_FLAG_NONE));
      }
      if (out_submitted) *out_submitted = iree_time_now();
      // Two sequential single-device waits rather than one two-device list:
      // the far side first, exactly as the copy baseline measures it, then the
      // near side, so a chain whose near side is still spinning on an
      // unsatisfiable flag cannot be reported as a completed exchange. In a
      // healthy chain the near side is already signalled and costs nothing.
      const iree_hal_semaphore_list_t far_wait = {1, &sem1, &v1};
      iree_status_t far = iree_hal_semaphore_list_wait(
          far_wait, iree_make_timeout_ms(2000), IREE_ASYNC_WAIT_FLAG_NONE);
      const iree_hal_semaphore_list_t near_wait = {1, &sem0, &v0};
      iree_status_t near = iree_hal_semaphore_list_wait(
          near_wait, iree_make_timeout_ms(2000), IREE_ASYNC_WAIT_FLAG_NONE);
      if (iree_status_is_ok(far) && iree_status_is_ok(near)) {
        return iree_ok_status();
      }
      DumpWedge(depth, base0, base1, rep_index);
      if (!iree_status_is_ok(far)) {
        iree_status_ignore(near);
        return far;
      }
      return near;
    };

    // Correctness: a fresh pattern written by the SOURCE OWNER must land in
    // the reader's local destination. Only meaningful at trips == 0.
    // Byte verification is only meaningful without the arithmetic chain.
    bool verified = cs.trips == 0;
    if (cs.trips == 0) {
      const uint32_t p0 = 0x11110000u | (uint32_t)cs.bytes;
      const uint32_t p1 = 0x22220000u | (uint32_t)cs.bytes;
      IREE_ASSERT_OK(Fill(cs.peer ? 1 : 0, src_for0, p0, cs.bytes));
      IREE_ASSERT_OK(Fill(cs.peer ? 0 : 1, src_for1, p1, cs.bytes));
      IREE_ASSERT_OK(Fill(0, sets[cs.uncached].dst[0], 0xDEADBEEFu, cs.bytes));
      IREE_ASSERT_OK(Fill(1, sets[cs.uncached].dst[1], 0xDEADBEEFu, cs.bytes));
      ResetFlags();
      rep_index = -1;
      iree_status_t st = RunChain(2, nullptr);
      if (!iree_status_is_ok(st)) {
        ReportShort("PE correctness chain depth 2", st);
        iree_status_ignore(st);
        verified = false;
        // A timed-out chain left a wait spinning; nothing after it is sound.
        abandoned = true;
      } else {
        std::vector<uint32_t> rb(cs.bytes / 4, 0);
        size_t bad0 = 0, bad1 = 0;
        IREE_ASSERT_OK(
            Download(0, sets[cs.uncached].dst[0], rb.data(), cs.bytes));
        for (uint32_t w : rb) {
          if (w != p0) ++bad0;
        }
        IREE_ASSERT_OK(
            Download(1, sets[cs.uncached].dst[1], rb.data(), cs.bytes));
        for (uint32_t w : rb) {
          if (w != p1) ++bad1;
        }
        fprintf(stderr, "[pe] %s: verify wrong dev0=%zu dev1=%zu of %zu\n",
                label, bad0, bad1, rb.size());
        verified = bad0 == 0 && bad1 == 0;
        EXPECT_EQ(bad0, 0u) << label;
        EXPECT_EQ(bad1, 0u) << label;
      }
    }

    fprintf(stderr, "[pe] --- %s --- verified=%s load=%.2f\n", label,
            cs.trips ? "n/a" : (verified ? "yes" : "NO"), LoadAverage());
    fprintf(stderr, "[pe] %6s | %12s %12s %12s %12s | %10s %10s\n", "depth",
            "total med", "total min", "total max", "total p90", "per-xchg",
            "submit/x");
    for (int depth : kDepths) {
      ResetFlags();
      std::vector<int64_t> samples;
      std::vector<int64_t> submit_samples;
      iree_status_t failure = iree_ok_status();
      for (int rep = 0; rep < kWarmup + kIters; ++rep) {
        rep_index = rep;
        if (kResetEveryRep && rep) ResetFlags();
        iree_time_t submitted = 0;
        const iree_time_t t0 = iree_time_now();
        failure = RunChain(depth, &submitted);
        if (!iree_status_is_ok(failure)) break;
        const iree_time_t t1 = iree_time_now();
        if (rep >= kWarmup) {
          samples.push_back((int64_t)(t1 - t0));
          submit_samples.push_back((int64_t)(submitted - t0));
        }
      }
      if (!iree_status_is_ok(failure)) {
        ReportShort(label, failure);
        iree_status_ignore(failure);
        fprintf(stderr, "[pe] %6d | FAILED\n", depth);
        fflush(stderr);
        abandoned = true;
        break;
      }
      const Stats st = Summarize(samples);
      const Stats sub = Summarize(submit_samples);
      fprintf(stderr,
              "[pe] %6d | %12.0f %12.0f %12.0f %12.0f | %10.0f %10.0f\n", depth,
              st.median_ns, st.min_ns, st.max_ns, st.p90_ns,
              st.median_ns / (double)depth, sub.median_ns / (double)depth);
      fprintf(stderr, "[pe-csv] %s,%d,%d,%.0f,%.0f,%.0f,%.0f,%.0f,%.2f\n",
              label, depth, st.n, st.median_ns, st.min_ns, st.max_ns,
              st.p90_ns, sub.median_ns, LoadAverage());
      fflush(stderr);
    }
    for (int i = 0; i < 2; ++i) {
      iree_hal_command_buffer_release(cb0[i]);
      iree_hal_command_buffer_release(cb1[i]);
    }
  }
  fprintf(stderr, "[pe] final load average: %.2f\n", LoadAverage());
  fprintf(stderr, "[pe] ==== END PEER-LOAD EXCHANGE ====\n");
  iree_hal_semaphore_release(sem0);
  iree_hal_semaphore_release(sem1);
  for (int i = 0; i < 2; ++i) iree_hal_semaphore_release(diag_sem[i]);
}

}  // namespace
}  // namespace iree::hal::amd::cts
