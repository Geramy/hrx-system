// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Executes hand-built command programs on a real HAL device. The default task
// device runs everywhere; --hal_device selects another registered driver.

#include "loom/runtime/command/hal_command_buffer.h"

#include <cstdint>
#include <cstring>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/alignment.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/init.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/runtime/command/format.h"
#include "loom/runtime/command/program.h"

IREE_FLAG(string, hal_device, "task", "HAL device URI used by the tests.");

namespace loom {
namespace {

// One rebindable buffer reference of a hand-built program.
struct ProgramRef {
  uint32_t root_index;
  uint64_t byte_offset;
  uint64_t byte_length;
};

// One fill or copy command of a hand-built program.
struct ProgramCommand {
  loom_cmd_program_command_kind_t kind;
  uint32_t operand_0;
  uint32_t operand_1;
  uint32_t operand_2;
};

// Builds a transfer-only program: no executables, entries or fixed roots.
static std::vector<uint8_t> BuildTransferProgram(
    uint32_t rebindable_count, uint32_t transient_index,
    uint64_t transient_length, const std::vector<ProgramRef>& refs,
    const std::vector<ProgramCommand>& commands) {
  loom_cmd_program_format_layout_t layout = {};
  IREE_CHECK_OK(loom_cmd_program_format_calculate_layout(
      /*launch_binding_count=*/0, (uint32_t)refs.size(),
      /*entry_schema_count=*/0, /*entry_schema_kind_count=*/0,
      /*argument_data_length=*/0, (uint32_t)commands.size(),
      /*parameter_root_count=*/0, /*parameter_count=*/0,
      /*parameter_key_length=*/0, &layout));
  std::vector<uint8_t> data(layout.total_length, 0);
  uint8_t* header = data.data();
  memcpy(header + LOOM_CMD_PROGRAM_HEADER_MAGIC_OFFSET,
         LOOM_CMD_PROGRAM_FORMAT_MAGIC, LOOM_CMD_PROGRAM_FORMAT_MAGIC_LENGTH);
  iree_unaligned_store_le_u16(header + LOOM_CMD_PROGRAM_HEADER_VERSION_OFFSET,
                              LOOM_CMD_PROGRAM_FORMAT_VERSION);
  iree_unaligned_store_le_u16(header + LOOM_CMD_PROGRAM_HEADER_SIZE_OFFSET,
                              LOOM_CMD_PROGRAM_HEADER_SIZE);
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_TOTAL_LENGTH_OFFSET,
      layout.total_length);
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_REBINDABLE_BINDING_COUNT_OFFSET,
      rebindable_count);
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_BUFFER_REF_COUNT_OFFSET,
      (uint32_t)refs.size());
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_COMMAND_COUNT_OFFSET,
      (uint32_t)commands.size());
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_LAUNCH_BINDING_TABLE_OFFSET,
      layout.launch_binding_offset);
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_BUFFER_REF_TABLE_OFFSET,
      layout.buffer_ref_offset);
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_ENTRY_SCHEMA_TABLE_OFFSET,
      layout.entry_schema_offset);
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_ENTRY_SCHEMA_KIND_TABLE_OFFSET,
      layout.entry_schema_kind_offset);
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_ARGUMENT_DATA_OFFSET,
      layout.argument_data_offset);
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_COMMAND_TABLE_OFFSET,
      layout.command_offset);
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_PARAMETER_ROOT_TABLE_OFFSET,
      layout.parameter_root_offset);
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_PARAMETER_TABLE_OFFSET,
      layout.parameter_offset);
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_PARAMETER_KEY_TABLE_OFFSET,
      layout.parameter_key_offset);
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_TRANSIENT_BINDING_INDEX_OFFSET,
      transient_index);
  iree_unaligned_store_le_u64(
      header + LOOM_CMD_PROGRAM_HEADER_TRANSIENT_BYTE_LENGTH_OFFSET,
      transient_length);
  iree_unaligned_store_le_u64(
      header + LOOM_CMD_PROGRAM_HEADER_TRANSIENT_MINIMUM_ALIGNMENT_OFFSET,
      transient_length ? 256 : 0);
  iree_unaligned_store_le_u32(
      header + LOOM_CMD_PROGRAM_HEADER_LAUNCH_COUNT_BINDING_INDEX_OFFSET,
      UINT32_MAX);
  for (size_t i = 0; i < refs.size(); ++i) {
    uint8_t* record = data.data() + layout.buffer_ref_offset +
                      i * LOOM_CMD_PROGRAM_BUFFER_REF_SIZE;
    iree_unaligned_store_le_u32(
        record + LOOM_CMD_PROGRAM_BUFFER_REF_ROLE_OFFSET,
        LOOM_CMD_PROGRAM_BUFFER_ROLE_REBINDABLE);
    iree_unaligned_store_le_u32(
        record + LOOM_CMD_PROGRAM_BUFFER_REF_ROOT_INDEX_OFFSET,
        refs[i].root_index);
    iree_unaligned_store_le_u64(
        record + LOOM_CMD_PROGRAM_BUFFER_REF_BYTE_OFFSET_OFFSET,
        refs[i].byte_offset);
    iree_unaligned_store_le_u64(
        record + LOOM_CMD_PROGRAM_BUFFER_REF_BYTE_LENGTH_OFFSET,
        refs[i].byte_length);
  }
  for (size_t i = 0; i < commands.size(); ++i) {
    uint8_t* record =
        data.data() + layout.command_offset + i * LOOM_CMD_PROGRAM_COMMAND_SIZE;
    iree_unaligned_store_le_u32(record + LOOM_CMD_PROGRAM_COMMAND_KIND_OFFSET,
                                (uint32_t)commands[i].kind);
    iree_unaligned_store_le_u32(
        record + LOOM_CMD_PROGRAM_COMMAND_OPERAND_0_OFFSET,
        commands[i].operand_0);
    iree_unaligned_store_le_u32(
        record + LOOM_CMD_PROGRAM_COMMAND_OPERAND_1_OFFSET,
        commands[i].operand_1);
    iree_unaligned_store_le_u32(
        record + LOOM_CMD_PROGRAM_COMMAND_OPERAND_2_OFFSET,
        commands[i].operand_2);
  }
  return data;
}

// Large enough that an unordered copy would observe partially written data.
constexpr uint64_t kLength = 4 * 1024 * 1024;
// Gap between the two private workspaces of a sequence, kept as a sentinel.
constexpr uint64_t kGap = 4096;
constexpr uint32_t kPattern = 0xA5C3E10Fu;
constexpr uint8_t kSentinel = 0x5A;

// A: fill its workspace, then (next wave) copy the workspace into x.
// Rebindable table: [x, workspace].
static std::vector<uint8_t> BuildProducer() {
  return BuildTransferProgram(
      /*rebindable_count=*/2, /*transient_index=*/1, kLength,
      {{1, 0, kLength}, {0, 0, kLength}},
      {{LOOM_CMD_PROGRAM_COMMAND_KIND_FILL, 0, kPattern, 4},
       {LOOM_CMD_PROGRAM_COMMAND_KIND_COPY_BARRIER, 0, 1, 0}});
}

// B: copy x into its workspace, then (next wave) copy the workspace into y.
// Rebindable table: [x, y, workspace]. Its first command reads A's output.
static std::vector<uint8_t> BuildConsumer() {
  return BuildTransferProgram(
      /*rebindable_count=*/3, /*transient_index=*/2, kLength,
      {{0, 0, kLength}, {2, 0, kLength}, {1, 0, kLength}},
      {{LOOM_CMD_PROGRAM_COMMAND_KIND_COPY, 0, 1, 0},
       {LOOM_CMD_PROGRAM_COMMAND_KIND_COPY_BARRIER, 1, 2, 0}});
}

class HalCommandBufferTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const iree_allocator_t allocator = iree_allocator_system();
    IREE_ASSERT_OK(iree_hal_driver_registry_allocate(allocator, &registry_));
    IREE_ASSERT_OK(iree_hal_register_all_available_drivers(registry_));
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        /*node_count=*/1, /*node_ids=*/nullptr,
        iree_async_proactor_pool_options_default(), allocator,
        &proactor_pool_));
    iree_hal_device_create_params_t params =
        iree_hal_device_create_params_default();
    params.proactor_pool = proactor_pool_;
    IREE_ASSERT_OK(iree_hal_create_device(
        registry_, iree_make_cstring_view(FLAG_hal_device), &params, allocator,
        &device_));
    IREE_ASSERT_OK(iree_async_frontier_tracker_create(
        iree_async_frontier_tracker_options_default(), allocator,
        &frontier_tracker_));
    IREE_ASSERT_OK(iree_hal_device_group_create_from_device(
        device_, frontier_tracker_, allocator, &device_group_));
    const iree_hal_device_queue_spec_t* queues =
        iree_hal_device_spec_queues(iree_hal_device_spec(device_));
    for (iree_host_size_t i = 0; i < queues->family_count; ++i) {
      if (queues->families[i].provisioned_queue_count &&
          iree_all_bits_set(queues->families[i].role_flags,
                            IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH |
                                IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER)) {
        queue_ = iree_hal_device_queue(
            device_, static_cast<iree_hal_queue_family_ordinal_t>(i), 0);
        break;
      }
    }
    ASSERT_NE(queue_, nullptr);
    const iree_hal_pool_family_access_t family_access = {
        .family = iree_hal_queue_family(queue_),
        .usage = IREE_HAL_BUFFER_USAGE_STORAGE | IREE_HAL_BUFFER_USAGE_TRANSFER,
    };
    const iree_hal_pool_scope_t pool_scope = {
        .family_count = 1,
        .families = &family_access,
    };
    iree_hal_slab_pool_options_t pool_options;
    iree_hal_slab_pool_options_initialize(&pool_options);
    pool_options.trace_name = IREE_SV("loom.command_sequence_test");
    IREE_ASSERT_OK(iree_hal_slab_pool_create(device_group_, pool_scope,
                                             &pool_options, allocator, &pool_));
    IREE_ASSERT_OK(iree_hal_semaphore_create(
        device_, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
        IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &semaphore_));
    producer_bytes_ = BuildProducer();
    consumer_bytes_ = BuildConsumer();
    IREE_ASSERT_OK(loom_cmd_program_parse(
        iree_make_const_byte_span(producer_bytes_.data(),
                                  producer_bytes_.size()),
        &producer_));
    IREE_ASSERT_OK(loom_cmd_program_parse(
        iree_make_const_byte_span(consumer_bytes_.data(),
                                  consumer_bytes_.size()),
        &consumer_));
    ASSERT_NO_FATAL_FAILURE(Allocate(kLength, &x_));
    ASSERT_NO_FATAL_FAILURE(Allocate(kLength, &y_));
    ASSERT_NO_FATAL_FAILURE(Allocate(2 * kLength + kGap, &workspace_));
  }

  void TearDown() override {
    iree_hal_buffer_release(workspace_);
    iree_hal_buffer_release(y_);
    iree_hal_buffer_release(x_);
    iree_hal_semaphore_release(semaphore_);
    iree_hal_pool_release(pool_);
    iree_hal_device_group_release(device_group_);
    iree_hal_device_release(device_);
    iree_async_frontier_tracker_release(frontier_tracker_);
    iree_async_proactor_pool_release(proactor_pool_);
    iree_hal_driver_registry_free(registry_);
  }

  void Allocate(uint64_t length, iree_hal_buffer_t** out_buffer) {
    IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
        pool_, iree_hal_make_pool_reservation_request(length, 256),
        iree_infinite_timeout(), out_buffer));
  }

  // Queue-ordered after every earlier operation; returns after completion.
  iree_status_t Upload(iree_hal_buffer_t* buffer,
                       const std::vector<uint8_t>& host) {
    const uint64_t wait = value_++;
    uint64_t signal = value_;
    const iree_hal_semaphore_list_t waits = {1, &semaphore_, (uint64_t*)&wait};
    const iree_hal_semaphore_list_t signals = {1, &semaphore_, &signal};
    IREE_RETURN_IF_ERROR(iree_hal_queue_upload_linear(
        queue_, waits, signals, host.data(), buffer, 0, host.size(),
        /*barriers=*/NULL));
    return iree_hal_semaphore_wait(semaphore_, signal, iree_infinite_timeout(),
                                   IREE_ASYNC_WAIT_FLAG_NONE);
  }

  iree_status_t Download(iree_hal_buffer_t* buffer,
                         std::vector<uint8_t>* host) {
    const uint64_t wait = value_++;
    uint64_t signal = value_;
    const iree_hal_semaphore_list_t waits = {1, &semaphore_, (uint64_t*)&wait};
    const iree_hal_semaphore_list_t signals = {1, &semaphore_, &signal};
    IREE_RETURN_IF_ERROR(iree_hal_queue_download_linear(
        queue_, waits, signals, buffer, 0, host->data(), host->size(),
        /*barriers=*/NULL));
    return iree_hal_semaphore_wait(semaphore_, signal, iree_infinite_timeout(),
                                   IREE_ASYNC_WAIT_FLAG_NONE);
  }

  // Submits without waiting; later operations order after it on the queue.
  iree_status_t Execute(iree_hal_command_buffer_t* command_buffer,
                        const std::vector<iree_hal_buffer_binding_t>& table) {
    const uint64_t wait = value_++;
    uint64_t signal = value_;
    const iree_hal_semaphore_list_t waits = {1, &semaphore_, (uint64_t*)&wait};
    const iree_hal_semaphore_list_t signals = {1, &semaphore_, &signal};
    const iree_hal_buffer_binding_table_t bindings = {table.size(),
                                                      table.data()};
    return iree_hal_queue_execute(queue_, waits, signals, command_buffer,
                                  bindings, IREE_HAL_QUEUE_EXECUTE_FLAG_NONE);
  }

  void Reset() {
    const std::vector<uint8_t> zeros(kLength, 0);
    const std::vector<uint8_t> sentinel(2 * kLength + kGap, kSentinel);
    IREE_ASSERT_OK(Upload(x_, zeros));
    IREE_ASSERT_OK(Upload(y_, zeros));
    IREE_ASSERT_OK(Upload(workspace_, sentinel));
  }

  void ExpectPattern(iree_hal_buffer_t* buffer) {
    std::vector<uint8_t> host(kLength, 0);
    IREE_ASSERT_OK(Download(buffer, &host));
    for (uint64_t i = 0; i < kLength; i += 4) {
      uint32_t word = 0;
      memcpy(&word, host.data() + i, sizeof(word));
      if (word != kPattern) {
        FAIL() << "byte " << i << " holds " << std::hex << word;
      }
    }
  }

  iree_hal_command_buffer_t* Record(const loom_cmd_program_t* program) {
    iree_hal_command_buffer_t* command_buffer = nullptr;
    IREE_CHECK_OK(loom_cmd_program_hal_command_buffer_create(
        iree_hal_queue_family(queue_), IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
        program, /*range=*/NULL, /*fixed_buffer_count=*/0,
        /*fixed_bindings=*/NULL, /*entry_count=*/0, /*entries=*/NULL,
        iree_allocator_system(), &command_buffer));
    return command_buffer;
  }

  iree_status_t RecordSequence(
      iree_host_size_t binding_capacity,
      const std::vector<loom_cmd_program_hal_sequence_element_t>& elements,
      iree_hal_command_buffer_t** out_command_buffer) {
    return loom_cmd_program_hal_command_buffer_create_sequence(
        iree_hal_queue_family(queue_), IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT,
        binding_capacity, elements.size(), elements.data(),
        iree_allocator_system(), out_command_buffer);
  }

  static loom_cmd_program_hal_sequence_element_t Element(
      const loom_cmd_program_t* program, uint32_t binding_table_base) {
    return {program, 0, nullptr, binding_table_base, 0, nullptr};
  }

  iree_hal_driver_registry_t* registry_ = nullptr;
  iree_async_proactor_pool_t* proactor_pool_ = nullptr;
  iree_async_frontier_tracker_t* frontier_tracker_ = nullptr;
  iree_hal_device_t* device_ = nullptr;
  iree_hal_device_group_t* device_group_ = nullptr;
  iree_hal_queue_t* queue_ = nullptr;
  iree_hal_semaphore_t* semaphore_ = nullptr;
  iree_hal_pool_t* pool_ = nullptr;
  // Next semaphore payload; each queue operation waits on the previous one.
  uint64_t value_ = 0;
  std::vector<uint8_t> producer_bytes_;
  std::vector<uint8_t> consumer_bytes_;
  loom_cmd_program_t producer_ = {};
  loom_cmd_program_t consumer_ = {};
  iree_hal_buffer_t* x_ = nullptr;
  iree_hal_buffer_t* y_ = nullptr;
  // Both private workspaces with a sentinel gap between them.
  iree_hal_buffer_t* workspace_ = nullptr;
};

TEST_F(HalCommandBufferTest, SeparateExecutesProduceThePattern) {
  ASSERT_NO_FATAL_FAILURE(Reset());
  iree_hal_command_buffer_t* producer = Record(&producer_);
  iree_hal_command_buffer_t* consumer = Record(&consumer_);
  IREE_ASSERT_OK(
      Execute(producer, {{x_, 0, kLength}, {workspace_, 0, kLength}}));
  IREE_ASSERT_OK(Execute(consumer, {{x_, 0, kLength},
                                    {y_, 0, kLength},
                                    {workspace_, kLength + kGap, kLength}}));
  ExpectPattern(x_);
  ExpectPattern(y_);
  iree_hal_command_buffer_release(consumer);
  iree_hal_command_buffer_release(producer);
}

// The consumer's first wave reads x, which only the producer's last wave
// writes: the result is the pattern only if the program boundary orders them.
TEST_F(HalCommandBufferTest, SequenceMatchesSeparateExecutes) {
  ASSERT_NO_FATAL_FAILURE(Reset());
  iree_hal_command_buffer_t* sequence = nullptr;
  IREE_ASSERT_OK(RecordSequence(
      /*binding_capacity=*/5, {Element(&producer_, 0), Element(&consumer_, 2)},
      &sequence));
  for (int iteration = 0; iteration < 3; ++iteration) {
    SCOPED_TRACE(iteration);
    ASSERT_NO_FATAL_FAILURE(Reset());
    IREE_ASSERT_OK(Execute(sequence, {{x_, 0, kLength},
                                      {workspace_, 0, kLength},
                                      {x_, 0, kLength},
                                      {y_, 0, kLength},
                                      {workspace_, kLength + kGap, kLength}}));
    ExpectPattern(x_);
    ExpectPattern(y_);
    // Each program wrote only its own binding range of the shared allocation.
    std::vector<uint8_t> workspace(2 * kLength + kGap, 0);
    IREE_ASSERT_OK(Download(workspace_, &workspace));
    for (uint64_t i = kLength; i < kLength + kGap; ++i) {
      ASSERT_EQ(workspace[i], kSentinel) << "gap byte " << i;
    }
  }
  iree_hal_command_buffer_release(sequence);
}

TEST_F(HalCommandBufferTest, SequenceRejectsUnplacedPrograms) {
  iree_hal_command_buffer_t* sequence = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        RecordSequence(5, {}, &sequence));
  // The consumer's slots [1, 4) overlap the producer's [0, 2).
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      RecordSequence(5, {Element(&producer_, 0), Element(&consumer_, 1)},
                     &sequence));
  // The consumer's slots [2, 5) exceed a four-entry table.
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      RecordSequence(4, {Element(&producer_, 0), Element(&consumer_, 2)},
                     &sequence));
  loom_cmd_program_hal_sequence_element_t miscounted = Element(&producer_, 0);
  miscounted.entry_count = 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        RecordSequence(2, {miscounted}, &sequence));
  EXPECT_EQ(sequence, nullptr);
}

}  // namespace
}  // namespace loom
