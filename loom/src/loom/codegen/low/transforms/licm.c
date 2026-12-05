// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/transforms/licm.h"

#include "loom/analysis/availability.h"
#include "loom/analysis/motion_policy.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/codegen/low/function.h"
#include "loom/codegen/low/pipeline/pass_environment.h"
#include "loom/codegen/low/representation_binding.h"
#include "loom/codegen/low/target_binding.h"
#include "loom/ir/module.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/op_defs.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/function_version.h"
#include "loom/transforms/cleanup/expression_scope.h"
#include "loom/util/cfg_dominance.h"
#include "loom/util/cfg_graph.h"
#include "loom/util/cfg_loop_nest.h"

#define LOOM_LOW_LICM_STATISTICS(V, statistics_type) \
  V(statistics_type, loops_visited, "loops-visited", \
    "Number of natural loops inspected.")            \
  V(statistics_type, ops_hoisted, "ops-hoisted",     \
    "Number of loop-invariant machine expressions hoisted.")

LOOM_PASS_STATISTICS_DEFINE(loom_low_licm_statistics,
                            loom_low_licm_statistics_t,
                            LOOM_LOW_LICM_STATISTICS)

static const loom_pass_info_t loom_low_licm_pass_info_storage = {
    .name = IREE_SVL("low-licm"),
    .description =
        IREE_SVL("Hoist loop-invariant machine expressions into preheaders."),
    .kind = LOOM_PASS_FUNCTION,
    .statistic_layout = &loom_low_licm_statistics_layout,
};

const loom_pass_info_t* loom_low_licm_pass_info(void) {
  return &loom_low_licm_pass_info_storage;
}

typedef struct loom_low_licm_context_t {
  // Module owning the function being transformed.
  loom_module_t* module;
  // Descriptor rows of the function's representation contract.
  const loom_low_descriptor_set_t* descriptor_set;
  // Rewriter maintaining ancestry and block order for moved operations.
  loom_rewriter_t* rewriter;
  // Pass statistics receiving loop and hoist counts.
  loom_low_licm_statistics_t* statistics;
  // True once any operation moved.
  bool changed;
} loom_low_licm_context_t;

// Execution may now reach the operation on paths that skipped it, including
// iterations taking another branch. Descriptor packets carry the target's
// speculation contract; an implicit state operand would observe or replace
// architectural state at the preheader instead of at its source position.
static bool loom_low_licm_op_can_speculate(
    const loom_low_licm_context_t* context, const loom_op_t* op) {
  if (op->result_count == 0 || op->region_count != 0 ||
      op->successor_count != 0) {
    return false;
  }
  const loom_trait_flags_t traits =
      loom_op_effective_traits(context->module, op);
  if (!loom_motion_op_is_speculation_compatible_with_traits(context->module, op,
                                                            traits) ||
      !loom_expression_can_share_result_ownership(context->module, op)) {
    return false;
  }
  loom_low_descriptor_packet_t packet = {0};
  loom_low_descriptor_packet_initialize(context->descriptor_set, op, &packet);
  if (packet.kind == LOOM_LOW_DESCRIPTOR_PACKET_NONE) {
    return loom_traits_are_safe_to_speculate(traits);
  }
  const loom_low_descriptor_t* descriptor = packet.descriptor;
  if (!iree_any_bit_set(descriptor->flags,
                        LOOM_LOW_DESCRIPTOR_FLAG_SAFE_TO_SPECULATE)) {
    return false;
  }
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(context->descriptor_set, descriptor, i);
    if (iree_any_bit_set(operand->flags,
                         LOOM_LOW_OPERAND_FLAG_STATE_READ |
                             LOOM_LOW_OPERAND_FLAG_STATE_WRITE)) {
      return false;
    }
  }
  return true;
}

// The loop's blocks occupy one contiguous run of |order| starting at its
// header, with definitions preceding their dominated uses. A single forward
// sweep therefore hoists complete invariant chains: an operation moved into
// the preheader is available to every later operand query.
static iree_status_t loom_low_licm_hoist_loop(
    loom_low_licm_context_t* context, loom_region_t* region,
    const loom_cfg_graph_t* graph, const loom_cfg_loop_nest_t* nest,
    const loom_availability_analysis_t* availability, const uint16_t* order,
    const uint16_t* order_positions, uint16_t loop_index) {
  const loom_cfg_natural_loop_t* loop = &nest->loops[loop_index];
  ++context->statistics->loops_visited;
  if (loop->entries.count != 1) {
    return iree_ok_status();
  }
  const uint16_t preheader_index =
      loom_cfg_graph_edge(graph, loop->entries.unique_index)
          ->source_block_index;
  if (graph->blocks[preheader_index].successor_count != 1) {
    return iree_ok_status();
  }
  loom_op_t* insertion_op = loom_region_block(region, preheader_index)->last_op;

  const iree_host_size_t order_count = graph->reverse_postorder.count;
  for (iree_host_size_t i = order_positions[loop->header_index];
       i < order_count &&
       loom_cfg_loop_nest_contains(nest, loop_index, order[i]);
       ++i) {
    loom_block_t* block = loom_region_block(region, order[i]);
    loom_op_t* op = block->first_op;
    while (op) {
      loom_op_t* next_op = op->next_op;
      if (loom_low_licm_op_can_speculate(context, op)) {
        bool available = false;
        IREE_RETURN_IF_ERROR(
            loom_availability_op_captures_are_available_before_op(
                availability, /*moving_root_op=*/NULL, insertion_op, op,
                &available));
        if (available) {
          IREE_RETURN_IF_ERROR(
              loom_rewriter_move_before(context->rewriter, op, insertion_op));
          ++context->statistics->ops_hoisted;
          context->changed = true;
        }
      }
      op = next_op;
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_low_licm_region(loom_low_licm_context_t* context,
                                          loom_region_t* region,
                                          iree_arena_allocator_t* arena) {
  if (region->block_count < 2) {
    return iree_ok_status();
  }
  loom_cfg_graph_t graph;
  IREE_RETURN_IF_ERROR(
      loom_cfg_graph_build(context->module, region, arena, &graph));
  if (graph.malformed || !graph.has_cycles) {
    return iree_ok_status();
  }
  loom_cfg_dominance_t dominance;
  IREE_RETURN_IF_ERROR(loom_cfg_dominance_build(&graph, arena, &dominance));
  if (!dominance.available) {
    return iree_ok_status();
  }
  loom_cfg_loop_nest_t nest;
  IREE_RETURN_IF_ERROR(
      loom_cfg_loop_nest_build(&graph, &dominance, arena, &nest));
  if (!nest.reducible || nest.loop_count == 0) {
    return iree_ok_status();
  }

  const iree_host_size_t order_count = graph.reverse_postorder.count;
  uint16_t* order = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, order_count, sizeof(*order), (void**)&order));
  IREE_RETURN_IF_ERROR(loom_cfg_loop_nest_order_blocks(&nest, arena, order));
  uint16_t* order_positions = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, graph.block_count,
                                                 sizeof(*order_positions),
                                                 (void**)&order_positions));
  for (iree_host_size_t i = 0; i < order_count; ++i) {
    order_positions[order[i]] = (uint16_t)i;
  }

  // Moving operations preserves the block topology both analyses describe.
  loom_availability_analysis_t availability = {
      .module = context->module,
      .arena = arena,
      .dominance =
          {
              .module = context->module,
              .arena = arena,
          },
  };
  IREE_RETURN_IF_ERROR(loom_dominance_info_add_cfg_graph(
      &availability.dominance, &graph, &dominance));

  // Child loops precede their parents in the nest.
  for (iree_host_size_t i = 0; i < nest.loop_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_low_licm_hoist_loop(context, region, &graph, &nest, &availability,
                                 order, order_positions, (uint16_t)i));
  }
  return iree_ok_status();
}

iree_status_t loom_low_licm_run(loom_pass_t* pass, loom_module_t* module,
                                loom_func_like_t function) {
  if (!loom_low_function_def_isa(function.op) ||
      !loom_func_like_body(function) ||
      loom_low_function_schedule(function.op) == LOOM_LOW_SCHEDULE_LOCKED ||
      loom_low_function_allocation(function.op) == LOOM_LOW_ALLOCATION_FIXED) {
    return iree_ok_status();
  }
  const loom_low_pass_capability_t* capability =
      loom_low_pass_capability_from_pass(pass);
  const loom_low_descriptor_registry_t* registry =
      loom_low_pass_capability_descriptor_registry(capability);
  loom_symbol_fact_table_t symbol_facts = {0};
  loom_symbol_fact_table_initialize(&symbol_facts, pass->arena);
  loom_low_resolved_target_t target = {0};
  IREE_RETURN_IF_ERROR(loom_low_resolve_function_target(
      module, &symbol_facts, function.op,
      loom_target_function_version_target_facts(pass->function_version),
      registry, pass->diagnostic_emitter, &target));
  if (!target.descriptor_set) {
    return iree_ok_status();
  }

  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, pass->arena);
  loom_low_licm_context_t context = {
      .module = module,
      .descriptor_set = target.descriptor_set,
      .rewriter = &rewriter,
      .statistics = loom_low_licm_statistics(pass),
  };
  iree_arena_allocator_t arena;
  iree_arena_initialize(pass->arena->block_pool, &arena);
  iree_status_t status = iree_ok_status();
  for (uint8_t i = 0;
       i < loom_func_like_region_count(function) && iree_status_is_ok(status);
       ++i) {
    loom_region_t* region = loom_func_like_region(function, i);
    if (!region) {
      continue;
    }
    iree_arena_reset(&arena);
    status = loom_low_licm_region(&context, region, &arena);
  }
  iree_arena_deinitialize(&arena);
  loom_rewriter_deinitialize(&rewriter);
  if (iree_status_is_ok(status) && context.changed) {
    loom_pass_mark_changed(pass);
  }
  return status;
}
