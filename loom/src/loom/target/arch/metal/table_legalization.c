// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/table_legalization.h"

#include "iree/base/internal/math.h"
#include "loom/ir/module.h"
#include "loom/ops/vector/ops.h"

typedef struct loom_metal_table_lookup_builder_t {
  // Builder positioned immediately before the lookup.
  loom_builder_t* builder;
  // Source location of the lookup.
  loom_location_id_t location;
  // vector<lanes x i32>: the carrier of every index-lane computation.
  loom_type_t word_type;
  // vector<lanes x i1>: the select-tree conditions.
  loom_type_t predicate_type;
} loom_metal_table_lookup_builder_t;

static loom_type_t loom_metal_table_vector_type(loom_scalar_type_t element,
                                                uint64_t count) {
  return loom_type_shaped_1d(LOOM_TYPE_VECTOR, element,
                             loom_dim_pack_static((int64_t)count), 0);
}

static loom_scalar_type_t loom_metal_table_integer_type(uint32_t bit_count) {
  switch (bit_count) {
    case 8:
      return LOOM_SCALAR_TYPE_I8;
    case 16:
      return LOOM_SCALAR_TYPE_I16;
    default:
      return LOOM_SCALAR_TYPE_I32;
  }
}

static iree_status_t loom_metal_table_splati(
    const loom_metal_table_lookup_builder_t* table, int64_t value,
    loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(
      table->builder, value, table->word_type, table->location, &op));
  *out_value = loom_vector_splati_result(op);
  return iree_ok_status();
}

// Returns the lanes of |index| whose bit |bit| is set.
static iree_status_t loom_metal_table_index_bit(
    const loom_metal_table_lookup_builder_t* table, loom_value_id_t index,
    uint32_t bit, loom_value_id_t zero, loom_value_id_t* out_predicate) {
  loom_value_id_t mask = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_metal_table_splati(table, (int64_t)1 << bit, &mask));
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_andi_build(
      table->builder, index, mask, table->word_type, table->location, &op));
  IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
      table->builder, LOOM_VECTOR_CMPI_PREDICATE_NE,
      loom_vector_andi_result(op), zero, table->word_type,
      table->predicate_type, table->location, &op));
  *out_predicate = loom_vector_cmpi_result(op);
  return iree_ok_status();
}

iree_status_t loom_metal_table_lookup_rewrite(
    loom_target_legalization_context_t* context, loom_op_t* op,
    bool* out_rewritten) {
  *out_rewritten = false;
  loom_module_t* module = context->module;
  const loom_value_id_t table_value = loom_vector_table_lookup_table(op);
  const loom_value_id_t indices = loom_vector_table_lookup_indices(op);
  const loom_type_t table_type = loom_module_value_type(module, table_value);
  const loom_type_t index_type = loom_module_value_type(module, indices);
  const loom_type_t result_type =
      loom_module_value_type(module, loom_vector_table_lookup_result(op));
  uint64_t entry_count = 0;
  uint64_t lane_count = 0;
  if (loom_type_rank(table_type) != 1 ||
      !loom_type_static_element_count(table_type, &entry_count) ||
      !loom_type_static_element_count(index_type, &lane_count) ||
      lane_count == 0 || entry_count == 0 ||
      (entry_count & (entry_count - 1)) != 0) {
    return iree_ok_status();
  }
  const loom_scalar_type_t entry_type = loom_type_element_type(table_type);
  const loom_scalar_type_t index_element_type =
      loom_type_element_type(index_type);
  const uint32_t entry_bits = loom_scalar_type_bitwidth(entry_type);
  const uint32_t index_bits = loom_scalar_type_bitwidth(index_element_type);
  if ((entry_bits != 8 && entry_bits != 16 && entry_bits != 32) ||
      (entry_type != LOOM_SCALAR_TYPE_I8 &&
       entry_type != LOOM_SCALAR_TYPE_I16 &&
       entry_type != LOOM_SCALAR_TYPE_I32 &&
       !loom_scalar_type_is_float(entry_type)) ||
      (index_element_type != LOOM_SCALAR_TYPE_I8 &&
       index_element_type != LOOM_SCALAR_TYPE_I16 &&
       index_element_type != LOOM_SCALAR_TYPE_I32)) {
    return iree_ok_status();
  }
  const uint64_t table_bits = entry_count * entry_bits;
  if (table_bits < 32 || table_bits > 32u * LOOM_METAL_TABLE_LOOKUP_MAX_WORDS) {
    return iree_ok_status();
  }
  const uint32_t word_count = (uint32_t)(table_bits / 32);
  const uint32_t entries_per_word = 32 / entry_bits;
  const uint32_t entry_shift = iree_math_count_trailing_zeros_u32(entry_bits);
  const uint32_t lane_index_bits =
      iree_math_count_trailing_zeros_u32(entries_per_word);
  const uint32_t word_index_bits =
      iree_math_count_trailing_zeros_u32(word_count);

  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  const loom_metal_table_lookup_builder_t table = {
      .builder = &rewriter->builder,
      .location = op->location,
      .word_type =
          loom_metal_table_vector_type(LOOM_SCALAR_TYPE_I32, lane_count),
      .predicate_type =
          loom_metal_table_vector_type(LOOM_SCALAR_TYPE_I1, lane_count),
  };
  loom_op_t* value_op = NULL;

  // Broadcast each 32-bit table word to every index lane.
  const loom_type_t packed_type =
      loom_metal_table_vector_type(LOOM_SCALAR_TYPE_I32, word_count);
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(table.builder, table_value,
                                                 table_type, packed_type,
                                                 table.location, &value_op));
  const loom_value_id_t packed = loom_vector_bitcast_result(value_op);
  loom_value_id_t words[LOOM_METAL_TABLE_LOOKUP_MAX_WORDS];
  for (uint32_t w = 0; w < word_count; ++w) {
    const int64_t position = w;
    IREE_RETURN_IF_ERROR(loom_vector_extract_build(
        table.builder, packed, NULL, 0, &position, 1,
        loom_type_scalar(LOOM_SCALAR_TYPE_I32), table.location, &value_op));
    IREE_RETURN_IF_ERROR(loom_vector_splat_build(
        table.builder, loom_vector_extract_result(value_op), table.word_type,
        table.location, &value_op));
    words[w] = loom_vector_splat_result(value_op);
  }

  // Flatten the index lanes and widen them to the 32-bit carrier.
  const loom_type_t flat_index_type =
      loom_metal_table_vector_type(index_element_type, lane_count);
  loom_value_id_t index = indices;
  if (!loom_type_equal(index_type, flat_index_type)) {
    IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(table.builder, index,
                                                   index_type, flat_index_type,
                                                   table.location, &value_op));
    index = loom_vector_bitcast_result(value_op);
  }
  if (index_bits != 32) {
    IREE_RETURN_IF_ERROR(
        loom_vector_extui_build(table.builder, index, flat_index_type,
                                table.word_type, table.location, &value_op));
    index = loom_vector_extui_result(value_op);
  }

  // Select tree over the word-index bits, lowest bit first.
  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_table_splati(&table, 0, &zero));
  for (uint32_t level = 0; level < word_index_bits; ++level) {
    loom_value_id_t taken = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_table_index_bit(
        &table, index, lane_index_bits + level, zero, &taken));
    const uint32_t remaining = word_count >> (level + 1);
    for (uint32_t w = 0; w < remaining; ++w) {
      IREE_RETURN_IF_ERROR(loom_vector_select_build(
          table.builder, taken, words[2 * w + 1], words[2 * w], table.word_type,
          table.location, &value_op));
      words[w] = loom_vector_select_result(value_op);
    }
  }
  loom_value_id_t value = words[0];

  // Shift the addressed entry to the bottom of its word and narrow it.
  const loom_scalar_type_t entry_integer_type =
      loom_metal_table_integer_type(entry_bits);
  const loom_type_t flat_entry_integer_type =
      loom_metal_table_vector_type(entry_integer_type, lane_count);
  if (entries_per_word > 1) {
    loom_value_id_t lane_mask = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(
        loom_metal_table_splati(&table, entries_per_word - 1, &lane_mask));
    loom_value_id_t scale = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_table_splati(&table, entry_shift, &scale));
    IREE_RETURN_IF_ERROR(loom_vector_andi_build(table.builder, index, lane_mask,
                                                table.word_type, table.location,
                                                &value_op));
    IREE_RETURN_IF_ERROR(loom_vector_shli_build(
        table.builder, 0, loom_vector_andi_result(value_op), scale,
        table.word_type, table.location, &value_op));
    IREE_RETURN_IF_ERROR(loom_vector_shrui_build(
        table.builder, value, loom_vector_shli_result(value_op),
        table.word_type, table.location, &value_op));
    IREE_RETURN_IF_ERROR(loom_vector_trunci_build(
        table.builder, loom_vector_shrui_result(value_op), table.word_type,
        flat_entry_integer_type, table.location, &value_op));
    value = loom_vector_trunci_result(value_op);
  }
  const loom_type_t flat_result_type =
      loom_metal_table_vector_type(entry_type, lane_count);
  if (entry_type != entry_integer_type) {
    IREE_RETURN_IF_ERROR(
        loom_vector_bitcast_build(table.builder, value, flat_entry_integer_type,
                                  flat_result_type, table.location, &value_op));
    value = loom_vector_bitcast_result(value_op);
  }
  if (!loom_type_equal(flat_result_type, result_type)) {
    IREE_RETURN_IF_ERROR(
        loom_vector_bitcast_build(table.builder, value, flat_result_type,
                                  result_type, table.location, &value_op));
    value = loom_vector_bitcast_result(value_op);
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &value, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &value, 1));
  *out_rewritten = true;
  return iree_ok_status();
}
