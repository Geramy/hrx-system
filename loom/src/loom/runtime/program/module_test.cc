// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/program/module.h"

#include "iree/testing/gtest.h"

namespace {

loom_cmd_program_transient_requirement_t Transient(uint32_t binding_index,
                                                   uint64_t length,
                                                   uint64_t alignment) {
  return {binding_index, length, alignment};
}

TEST(RuntimeStageLayoutTest, OrdinaryStageInsertsItsWorkspace) {
  loom_runtime_stage_t stage = {};
  stage.binding_count = 6;
  stage.transient = Transient(6, 1000, 256);
  const loom_runtime_stage_layout_t layout = loom_runtime_stage_layout(&stage);
  EXPECT_EQ(layout.table_count, 7);
  EXPECT_EQ(layout.workspace.allocation_size, 1000u);
  EXPECT_EQ(layout.workspace.min_alignment, 256u);
  EXPECT_EQ(layout.workspaces[0].slot, 6);
  EXPECT_EQ(layout.workspaces[0].offset, 0u);
  EXPECT_EQ(layout.workspaces[0].length, 1000u);
  EXPECT_EQ(layout.workspaces[1].length, 0u);
  for (uint16_t i = 0; i < 6; ++i) {
    EXPECT_EQ(loom_runtime_stage_binding_slot(&stage, i), i);
  }
}

TEST(RuntimeStageLayoutTest, StageWithoutWorkspaceBindsBuffersOnly) {
  loom_runtime_stage_t stage = {};
  stage.binding_count = 7;
  stage.transient = Transient(UINT32_MAX, 0, 0);
  const loom_runtime_stage_layout_t layout = loom_runtime_stage_layout(&stage);
  EXPECT_EQ(layout.table_count, 7);
  EXPECT_EQ(layout.workspace.allocation_size, 0u);
  EXPECT_EQ(loom_runtime_stage_binding_slot(&stage, 6), 6);
}

// Matches the binding table loom_runtime_jit_stage_record_sequence records:
// each program's own table, concatenated, with each workspace placed at an
// aligned offset of one shared allocation.
TEST(RuntimeStageLayoutTest, SequenceConcatenatesProgramTables) {
  loom_runtime_stage_t stage = {};
  stage.binding_count = 6 + 7;
  stage.transient = Transient(6, 1000, 256);
  stage.sequence.binding_count = 7;
  stage.sequence.transient = Transient(7, 3000, 4096);
  const loom_runtime_stage_layout_t layout = loom_runtime_stage_layout(&stage);
  EXPECT_EQ(layout.table_count, 15);
  EXPECT_EQ(layout.workspaces[0].slot, 6);
  EXPECT_EQ(layout.workspaces[0].offset, 0u);
  EXPECT_EQ(layout.workspaces[0].length, 1000u);
  EXPECT_EQ(layout.workspaces[1].slot, 14);
  EXPECT_EQ(layout.workspaces[1].offset, 4096u);
  EXPECT_EQ(layout.workspaces[1].length, 3000u);
  EXPECT_EQ(layout.workspace.allocation_size, 4096u + 3000u);
  EXPECT_EQ(layout.workspace.min_alignment, 4096u);
  for (uint16_t i = 0; i < 6; ++i) {
    EXPECT_EQ(loom_runtime_stage_binding_slot(&stage, i), i);
  }
  for (uint16_t i = 0; i < 7; ++i) {
    EXPECT_EQ(loom_runtime_stage_binding_slot(&stage, 6 + i), 7 + i);
  }
}

TEST(RuntimeStageLayoutTest, SequenceWithoutFirstWorkspaceStartsAfterBuffers) {
  loom_runtime_stage_t stage = {};
  stage.binding_count = 2 + 3;
  stage.transient = Transient(UINT32_MAX, 0, 0);
  stage.sequence.binding_count = 3;
  stage.sequence.transient = Transient(3, 512, 64);
  const loom_runtime_stage_layout_t layout = loom_runtime_stage_layout(&stage);
  EXPECT_EQ(layout.table_count, 6);
  EXPECT_EQ(layout.workspaces[0].length, 0u);
  EXPECT_EQ(layout.workspaces[1].slot, 5);
  EXPECT_EQ(layout.workspaces[1].offset, 0u);
  EXPECT_EQ(layout.workspace.allocation_size, 512u);
  EXPECT_EQ(loom_runtime_stage_binding_slot(&stage, 2), 2);
  EXPECT_EQ(loom_runtime_stage_binding_slot(&stage, 4), 4);
}

}  // namespace
