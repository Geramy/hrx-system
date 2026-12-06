// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/lower/source_representation.h"

#include "loom/codegen/low/lower/matrix_fragment_representation.h"
#include "loom/codegen/low/lower/representation_observer.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/arch/metal/lower/index.h"
#include "loom/target/arch/metal/lower/matrix_fragment.h"

// Index rows use actions after the matrix fragment actions.
#define LOOM_METAL_SOURCE_INDEX_ACTION(action) \
  ((uint8_t)LOOM_METAL_MATRIX_ACTION_COUNT_ + (uint8_t)(action))

static bool loom_metal_source_representation_relation(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, const loom_value_relation_t* relation,
    loom_low_lower_representation_recorder_t* recorder) {
  if (loom_metal_index_representation_relation(user_data, context, source_op,
                                               relation, recorder)) {
    return true;
  }
  return loom_metal_matrix_representation_relation(user_data, context,
                                                   source_op, relation,
                                                   recorder);
}

static void loom_metal_source_representation_observe_boundary(
    void* user_data, uint8_t action,
    loom_low_lower_representation_boundary_flags_t flags,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  if (action >= LOOM_METAL_SOURCE_INDEX_ACTION(0)) {
    IREE_ASSERT(action < LOOM_METAL_SOURCE_INDEX_ACTION(
                             LOOM_METAL_INDEX_BOUNDARY_LOOP + 1),
                "unknown Metal representation action");
    loom_metal_index_representation_observe_boundary(
        (loom_metal_index_boundary_action_t)(action -
                                             LOOM_METAL_SOURCE_INDEX_ACTION(0)),
        context, source_op, recorder);
    return;
  }
  // scf.select chooses index carriers and accumulator payloads alike.
  if (source_op->kind == LOOM_OP_SCF_SELECT) {
    loom_metal_index_representation_observe_boundary(
        LOOM_METAL_INDEX_BOUNDARY_ARITHMETIC, context, source_op, recorder);
  }
  loom_metal_matrix_representation_observe_boundary(
      user_data, action, flags, context, source_op, recorder);
}

static void loom_metal_source_representation_observe_callable_boundary(
    void* user_data,
    loom_low_lower_representation_callable_boundary_kind_t kind,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  loom_metal_index_representation_observe_callable_boundary(
      user_data, kind, context, source_op, recorder);
  loom_metal_matrix_representation_observe_callable_boundary(
      user_data, kind, context, source_op, recorder);
}

static void loom_metal_source_representation_observe_unclaimed_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, uint16_t source_operand_index,
    loom_low_lower_representation_recorder_t* recorder) {
  loom_metal_index_representation_observe_unclaimed_operand(
      user_data, context, source_op, source_operand_index, recorder);
  loom_metal_matrix_representation_observe_unclaimed_operand(
      user_data, context, source_op, source_operand_index, recorder);
}

#define LOOM_METAL_SOURCE_INDEX_BOUNDARY(op_kind, action)                 \
  {op_kind, LOOM_METAL_SOURCE_INDEX_ACTION(LOOM_METAL_INDEX_BOUNDARY_##action), \
   LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS}

// Rows are ordered by operation kind: scf, vector, index, then kernel.
static const loom_low_lower_representation_boundary_t
    kMetalSourceRepresentationBoundaries[] = {
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_SCF_FOR, LOOP),
        {LOOM_OP_SCF_SELECT, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_SELECT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_VECTOR_EXTRACT, LOOM_METAL_MATRIX_ACTION_EXTRACT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_VECTOR_FRAGMENT_LOAD,
         LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_MEMORY,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_VECTOR_FRAGMENT_STORE,
         LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_MEMORY,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_VECTOR_SELECT, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_SELECT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_VECTOR_EXTSI, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_EXTUI, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_TRUNCI, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_FPTOSI, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_FPTOUI, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_BITCAST,
         LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_ALL},
        {LOOM_OP_VECTOR_MMA, LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_MMA,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_VECTOR_FRAGMENT, LOOM_METAL_MATRIX_ACTION_FRAGMENT,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_NONE},
        {LOOM_OP_VECTOR_FRAGMENT_REPACK,
         LOOM_LOW_LOWER_MATRIX_FRAGMENT_ACTION_PIN_VALUE,
         LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_OPERANDS |
             LOOM_LOW_LOWER_REPRESENTATION_BOUNDARY_FLAG_RESULTS},
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_CONSTANT, RESULT),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_CAST, CAST),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_ADD, ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_SUB, ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_MUL, ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_DIV, ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_REM, ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_DIVREM, ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_MIN, ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_MAX, ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_MADD, ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_ANDI, ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_ORI, ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_XORI, ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_SHLI, SHIFT),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_SHRSI, SHIFT),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_SHRUI, SHIFT),
        // Bit counts are defined on the native carrier.
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_CTLZI, RESULT),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_CTTZI, RESULT),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_INDEX_CTPOPI, RESULT),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_KERNEL_SUBGROUP_SHUFFLE,
                                         ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(LOOM_OP_KERNEL_SUBGROUP_BROADCAST,
                                         ARITHMETIC),
        LOOM_METAL_SOURCE_INDEX_BOUNDARY(
            LOOM_OP_KERNEL_SUBGROUP_BROADCAST_FIRST, ARITHMETIC),
};
static const loom_low_lower_representation_boundary_span_t
    kMetalSourceRepresentationBoundarySpans[LOOM_DIALECT_KERNEL -
                                            LOOM_DIALECT_SCF + 1] = {
        [LOOM_DIALECT_SCF - LOOM_DIALECT_SCF] = {0, 2},
        [LOOM_DIALECT_VECTOR - LOOM_DIALECT_SCF] = {2, 13},
        [LOOM_DIALECT_INDEX - LOOM_DIALECT_SCF] = {15, 20},
        [LOOM_DIALECT_KERNEL - LOOM_DIALECT_SCF] = {35, 3},
};
static_assert(IREE_ARRAYSIZE(kMetalSourceRepresentationBoundaries) ==
                  2 + 13 + 20 + 3,
              "Metal representation spans must cover every boundary");
static_assert(LOOM_DIALECT_SCF < LOOM_DIALECT_VECTOR &&
                  LOOM_DIALECT_VECTOR < LOOM_DIALECT_INDEX &&
                  LOOM_DIALECT_INDEX < LOOM_DIALECT_KERNEL,
              "Metal representation boundaries are ordered by dialect");
static_assert((loom_op_kind_t)LOOM_OP_SCF_FOR <
                      (loom_op_kind_t)LOOM_OP_SCF_SELECT &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_EXTRACT <
                      (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT_LOAD &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT_LOAD <
                      (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT_STORE &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT_STORE <
                      (loom_op_kind_t)LOOM_OP_VECTOR_SELECT &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_SELECT <
                      (loom_op_kind_t)LOOM_OP_VECTOR_EXTSI &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_EXTSI <
                      (loom_op_kind_t)LOOM_OP_VECTOR_EXTUI &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_EXTUI <
                      (loom_op_kind_t)LOOM_OP_VECTOR_TRUNCI &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_TRUNCI <
                      (loom_op_kind_t)LOOM_OP_VECTOR_FPTOSI &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_FPTOSI <
                      (loom_op_kind_t)LOOM_OP_VECTOR_FPTOUI &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_FPTOUI <
                      (loom_op_kind_t)LOOM_OP_VECTOR_BITCAST &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_BITCAST <
                      (loom_op_kind_t)LOOM_OP_VECTOR_MMA &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_MMA <
                      (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT &&
                  (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT <
                      (loom_op_kind_t)LOOM_OP_VECTOR_FRAGMENT_REPACK,
              "Metal vector representation boundaries must remain ordered");

static const loom_low_lower_representation_provider_t
    kMetalSourceRepresentationProvider = {
        .relation = loom_metal_source_representation_relation,
        .observe_boundary = loom_metal_source_representation_observe_boundary,
        .observe_callable_boundary =
            loom_metal_source_representation_observe_callable_boundary,
        .observe_unclaimed_operand =
            loom_metal_source_representation_observe_unclaimed_operand,
        .boundaries = kMetalSourceRepresentationBoundaries,
        .boundary_spans = kMetalSourceRepresentationBoundarySpans,
        .boundary_count =
            IREE_ARRAYSIZE(kMetalSourceRepresentationBoundaries),
        .boundary_dialect_base_id = LOOM_DIALECT_SCF,
        .boundary_dialect_count =
            IREE_ARRAYSIZE(kMetalSourceRepresentationBoundarySpans),
        .relation_mask = LOOM_VALUE_RELATION_MASK_ALL,
};

const loom_low_lower_source_plan_observer_t
    loom_metal_source_representation_observer = {
        .begin = loom_low_lower_representation_observer_begin,
        .observe = loom_low_lower_representation_observer_observe,
        .end = loom_low_lower_representation_observer_end,
        .user_data = (void*)&kMetalSourceRepresentationProvider,
};
