// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/decode_legalization.h"

#include <stdint.h>

#include "loom/ir/module.h"
#include "loom/ops/encoding/auxiliary.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/util/fact_extensions.h"

// E2M1 elements in one 32-bit payload word.
#define LOOM_METAL_E2M1_WORD_ELEMENTS 8
#define LOOM_METAL_E2M1_MAX_WORDS 16
// Scale bytes in one 32-bit word.
#define LOOM_METAL_SCALES_PER_WORD 4

typedef struct loom_metal_decode_t {
  // Interpretation of the payload and scale.
  loom_value_fact_encoded_operand_schema_t schema;
  // vector<words x i32> payload.
  loom_value_id_t payload;
  // vector<n x i32> of packed scale bytes, or invalid without a scale.
  loom_value_id_t scale;
  // Number of payload words.
  uint32_t word_count;
  // Result element type.
  loom_scalar_type_t result_element_type;
} loom_metal_decode_t;

typedef struct loom_metal_decode_builder_t {
  // Builder positioned immediately before the decode.
  loom_builder_t* builder;
  // Source location of the decode.
  loom_location_id_t location;
} loom_metal_decode_builder_t;

static loom_type_t loom_metal_decode_lanes(loom_scalar_type_t element) {
  return loom_type_shaped_1d(
      LOOM_TYPE_VECTOR, element,
      loom_dim_pack_static(LOOM_METAL_E2M1_WORD_ELEMENTS), 0);
}

// Returns the length of a rank-one static i32 vector, or zero.
static uint64_t loom_metal_decode_word_count(const loom_module_t* module,
                                             loom_value_id_t value) {
  const loom_type_t type = loom_module_value_type(module, value);
  uint64_t count = 0;
  if (!loom_type_is_vector(type) || loom_type_rank(type) != 1 ||
      loom_type_element_type(type) != LOOM_SCALAR_TYPE_I32 ||
      !loom_type_static_element_count(type, &count)) {
    return 0;
  }
  return count;
}

static bool loom_metal_decode_match(loom_target_legalization_context_t* context,
                                    const loom_op_t* op,
                                    loom_metal_decode_t* out_decode) {
  const loom_module_t* module = context->module;
  loom_value_fact_encoding_summary_t summary = {0};
  if (!loom_value_facts_query_encoding_summary(
          &context->fact_table->context,
          loom_value_fact_table_lookup(context->fact_table,
                                       loom_vector_decode_schema(op)),
          &summary)) {
    return false;
  }
  const loom_value_fact_encoded_operand_schema_t schema =
      summary.storage_schema.encoded_operand;
  if (schema.element_format != LOOM_VALUE_FACT_NUMERIC_FORMAT_F4_E2M1 ||
      schema.payload_packing !=
          LOOM_VALUE_FACT_PAYLOAD_PACKING_LITTLE_ENDIAN_NIBBLES ||
      schema.secondary_scale_format != LOOM_VALUE_FACT_NUMERIC_FORMAT_NONE ||
      schema.rounding_policy != LOOM_VALUE_FACT_ROUNDING_POLICY_NONE ||
      schema.codebook_policy != LOOM_VALUE_FACT_CODEBOOK_POLICY_NONE ||
      schema.sparsity_policy != LOOM_VALUE_FACT_SPARSITY_POLICY_NONE) {
    return false;
  }

  const loom_value_id_t payload = loom_vector_decode_payload(op);
  const uint64_t word_count = loom_metal_decode_word_count(module, payload);
  const loom_type_t result_type =
      loom_module_value_type(module, loom_vector_decode_result(op));
  const loom_scalar_type_t result_element_type =
      loom_type_element_type(result_type);
  uint64_t element_count = 0;
  if (word_count == 0 || word_count > LOOM_METAL_E2M1_MAX_WORDS ||
      loom_type_rank(result_type) != 1 ||
      !loom_type_static_element_count(result_type, &element_count) ||
      element_count != word_count * LOOM_METAL_E2M1_WORD_ELEMENTS ||
      schema.payload_element_count != element_count ||
      (result_element_type != LOOM_SCALAR_TYPE_F16 &&
       result_element_type != LOOM_SCALAR_TYPE_BF16 &&
       result_element_type != LOOM_SCALAR_TYPE_F32)) {
    return false;
  }

  loom_encoding_auxiliary_view_t auxiliary = {0};
  if (!loom_encoding_auxiliary_view_resolve(
          module, loom_vector_decode_auxiliary(op),
          loom_vector_decode_auxiliary_names(op), &auxiliary, NULL)) {
    return false;
  }
  loom_value_id_t scale = LOOM_VALUE_ID_INVALID;
  if (schema.scale_operand_count == 0) {
    if (schema.affine_policy != LOOM_VALUE_FACT_AFFINE_POLICY_NONE ||
        auxiliary.present_keys != 0) {
      return false;
    }
  } else {
    const uint32_t group = schema.scale_group.element_count;
    if (schema.scale_operand_count != 1 ||
        schema.affine_policy != LOOM_VALUE_FACT_AFFINE_POLICY_SCALE_ONLY ||
        schema.scale_topology != LOOM_VALUE_FACT_SCALE_TOPOLOGY_BLOCK_1D ||
        (schema.scale_format != LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E8M0 &&
         schema.scale_format != LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E4M3FN) ||
        group == 0 || group % LOOM_METAL_E2M1_WORD_ELEMENTS != 0 ||
        auxiliary.present_keys != loom_encoding_auxiliary_key_flag(
                                      LOOM_ENCODING_AUXILIARY_KEY_SCALE)) {
      return false;
    }
    scale = auxiliary.values[LOOM_ENCODING_AUXILIARY_KEY_SCALE];
    const uint64_t scale_count = (element_count + group - 1) / group;
    if (loom_metal_decode_word_count(module, scale) *
            LOOM_METAL_SCALES_PER_WORD <
        scale_count) {
      return false;
    }
  }
  *out_decode = (loom_metal_decode_t){
      .schema = schema,
      .payload = payload,
      .scale = scale,
      .word_count = (uint32_t)word_count,
      .result_element_type = result_element_type,
  };
  return true;
}

static iree_status_t loom_metal_decode_word(
    const loom_metal_decode_builder_t* state, loom_value_id_t vector,
    int64_t ordinal, loom_value_id_t* out_word) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_extract_build(
      state->builder, vector, NULL, 0, &ordinal, 1,
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), state->location, &op));
  *out_word = loom_vector_extract_result(op);
  return iree_ok_status();
}

static iree_status_t loom_metal_decode_constant(
    const loom_metal_decode_builder_t* state, int64_t value,
    loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_constant_build(
      state->builder, loom_attr_i64(value),
      loom_type_scalar(LOOM_SCALAR_TYPE_I32), state->location, &op));
  *out_value = loom_scalar_constant_result(op);
  return iree_ok_status();
}

static iree_status_t loom_metal_decode_splat(
    const loom_metal_decode_builder_t* state, int64_t value,
    loom_value_id_t* out_value) {
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_vector_splati_build(
      state->builder, value, loom_metal_decode_lanes(LOOM_SCALAR_TYPE_I32),
      state->location, &op));
  *out_value = loom_vector_splati_result(op);
  return iree_ok_status();
}

// Builds the f32 value of an E4M3FN scale in the low byte of |word|.
static iree_status_t loom_metal_decode_e4m3fn_scale(
    const loom_metal_decode_builder_t* state, loom_value_id_t word,
    loom_value_id_t* out_scale) {
  const loom_type_t i8_type = loom_type_scalar(LOOM_SCALAR_TYPE_I8);
  const loom_type_t e4m3_type = loom_type_scalar(LOOM_SCALAR_TYPE_F8E4M3);
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_scalar_trunci_build(
      state->builder, word, loom_type_scalar(LOOM_SCALAR_TYPE_I32), i8_type,
      state->location, &op));
  IREE_RETURN_IF_ERROR(
      loom_scalar_bitcast_build(state->builder, loom_scalar_trunci_result(op),
                                i8_type, e4m3_type, state->location, &op));
  IREE_RETURN_IF_ERROR(loom_scalar_extf_build(
      state->builder, 0, loom_scalar_bitcast_result(op), e4m3_type,
      loom_type_scalar(LOOM_SCALAR_TYPE_F32), state->location, &op));
  *out_scale = loom_scalar_extf_result(op);
  return iree_ok_status();
}

// Builds the f32 value of an E8M0 scale in the low byte of |word|. The byte is
// an f32 exponent, except that code 0 is 2^-127 and code 255 is NaN.
static iree_status_t loom_metal_decode_e8m0_scale(
    const loom_metal_decode_builder_t* state, loom_value_id_t word,
    loom_value_id_t* out_scale) {
  const loom_type_t i32_type = loom_type_scalar(LOOM_SCALAR_TYPE_I32);
  loom_builder_t* builder = state->builder;
  const loom_location_id_t location = state->location;
  loom_value_id_t mask = LOOM_VALUE_ID_INVALID;
  loom_value_id_t exponent_shift = LOOM_VALUE_ID_INVALID;
  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  loom_value_id_t minimum = LOOM_VALUE_ID_INVALID;
  loom_value_id_t nan = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_decode_constant(state, 0xFF, &mask));
  IREE_RETURN_IF_ERROR(loom_metal_decode_constant(state, 23, &exponent_shift));
  IREE_RETURN_IF_ERROR(loom_metal_decode_constant(state, 0, &zero));
  IREE_RETURN_IF_ERROR(loom_metal_decode_constant(state, 0x00400000, &minimum));
  IREE_RETURN_IF_ERROR(loom_metal_decode_constant(state, 0x7FC00000, &nan));
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_scalar_andi_build(builder, word, mask, i32_type, location, &op));
  const loom_value_id_t code = loom_scalar_andi_result(op);
  IREE_RETURN_IF_ERROR(loom_scalar_shli_build(builder, 0, code, exponent_shift,
                                              i32_type, location, &op));
  loom_value_id_t bits = loom_scalar_shli_result(op);
  IREE_RETURN_IF_ERROR(loom_scalar_cmpi_build(
      builder, LOOM_SCALAR_CMPI_PREDICATE_EQ, code, zero, location, &op));
  IREE_RETURN_IF_ERROR(
      loom_scf_select_build(builder, loom_scalar_cmpi_result(op), minimum, bits,
                            i32_type, location, &op));
  bits = loom_scf_select_result(op);
  IREE_RETURN_IF_ERROR(loom_scalar_cmpi_build(
      builder, LOOM_SCALAR_CMPI_PREDICATE_EQ, code, mask, location, &op));
  IREE_RETURN_IF_ERROR(
      loom_scf_select_build(builder, loom_scalar_cmpi_result(op), nan, bits,
                            i32_type, location, &op));
  IREE_RETURN_IF_ERROR(loom_scalar_bitcast_build(
      builder, loom_scf_select_result(op), i32_type,
      loom_type_scalar(LOOM_SCALAR_TYPE_F32), location, &op));
  *out_scale = loom_scalar_bitcast_result(op);
  return iree_ok_status();
}

// Builds eight f32 lanes of scale |ordinal|.
static iree_status_t loom_metal_decode_scale(
    const loom_metal_decode_builder_t* state, const loom_metal_decode_t* decode,
    uint32_t ordinal, loom_value_id_t* out_scales) {
  loom_op_t* op = NULL;
  loom_value_id_t word = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_decode_word(
      state, decode->scale, ordinal / LOOM_METAL_SCALES_PER_WORD, &word));
  const uint32_t shift = 8 * (ordinal % LOOM_METAL_SCALES_PER_WORD);
  if (shift != 0) {
    loom_value_id_t amount = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_decode_constant(state, shift, &amount));
    IREE_RETURN_IF_ERROR(loom_scalar_shrui_build(
        state->builder, word, amount, loom_type_scalar(LOOM_SCALAR_TYPE_I32),
        state->location, &op));
    word = loom_scalar_shrui_result(op);
  }
  loom_value_id_t scale = LOOM_VALUE_ID_INVALID;
  if (decode->schema.scale_format == LOOM_VALUE_FACT_NUMERIC_FORMAT_F8_E8M0) {
    IREE_RETURN_IF_ERROR(loom_metal_decode_e8m0_scale(state, word, &scale));
  } else {
    IREE_RETURN_IF_ERROR(loom_metal_decode_e4m3fn_scale(state, word, &scale));
  }
  IREE_RETURN_IF_ERROR(loom_vector_splat_build(
      state->builder, scale, loom_metal_decode_lanes(LOOM_SCALAR_TYPE_F32),
      state->location, &op));
  *out_scales = loom_vector_splat_result(op);
  return iree_ok_status();
}

// Builds the eight f32 values of one payload word.
static iree_status_t loom_metal_decode_e2m1(
    const loom_metal_decode_builder_t* state, loom_value_id_t word,
    loom_value_id_t* out_values) {
  const loom_type_t i32_lanes = loom_metal_decode_lanes(LOOM_SCALAR_TYPE_I32);
  loom_builder_t* builder = state->builder;
  const loom_location_id_t location = state->location;
  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  loom_value_id_t four = LOOM_VALUE_ID_INVALID;
  loom_value_id_t magnitude_mask = LOOM_VALUE_ID_INVALID;
  loom_value_id_t two = LOOM_VALUE_ID_INVALID;
  loom_value_id_t half = LOOM_VALUE_ID_INVALID;
  loom_value_id_t mantissa_shift = LOOM_VALUE_ID_INVALID;
  loom_value_id_t exponent_bias = LOOM_VALUE_ID_INVALID;
  loom_value_id_t sign_shift = LOOM_VALUE_ID_INVALID;
  loom_value_id_t sign_mask = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_decode_constant(state, 0, &zero));
  IREE_RETURN_IF_ERROR(loom_metal_decode_constant(state, 4, &four));
  IREE_RETURN_IF_ERROR(loom_metal_decode_splat(state, 7, &magnitude_mask));
  IREE_RETURN_IF_ERROR(loom_metal_decode_splat(state, 2, &two));
  IREE_RETURN_IF_ERROR(loom_metal_decode_splat(state, 0x3F000000, &half));
  IREE_RETURN_IF_ERROR(loom_metal_decode_splat(state, 22, &mantissa_shift));
  IREE_RETURN_IF_ERROR(
      loom_metal_decode_splat(state, 126 << 23, &exponent_bias));
  IREE_RETURN_IF_ERROR(loom_metal_decode_splat(state, 28, &sign_shift));
  IREE_RETURN_IF_ERROR(loom_metal_decode_splat(state, INT32_MIN, &sign_mask));

  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(
      loom_vector_splat_build(builder, word, i32_lanes, location, &op));
  const loom_value_id_t words = loom_vector_splat_result(op);
  IREE_RETURN_IF_ERROR(
      loom_vector_iota_build(builder, zero, four, i32_lanes, location, &op));
  IREE_RETURN_IF_ERROR(loom_vector_shrui_build(
      builder, words, loom_vector_iota_result(op), i32_lanes, location, &op));
  const loom_value_id_t codes = loom_vector_shrui_result(op);
  IREE_RETURN_IF_ERROR(loom_vector_andi_build(builder, codes, magnitude_mask,
                                              i32_lanes, location, &op));
  const loom_value_id_t magnitude = loom_vector_andi_result(op);

  // Magnitudes 0 and 1 are the subnormal values 0.0 and 0.5.
  IREE_RETURN_IF_ERROR(loom_vector_muli_build(builder, 0, magnitude, half,
                                              i32_lanes, location, &op));
  const loom_value_id_t subnormal = loom_vector_muli_result(op);
  IREE_RETURN_IF_ERROR(loom_vector_shli_build(
      builder, 0, magnitude, mantissa_shift, i32_lanes, location, &op));
  IREE_RETURN_IF_ERROR(
      loom_vector_addi_build(builder, 0, loom_vector_shli_result(op),
                             exponent_bias, i32_lanes, location, &op));
  const loom_value_id_t normal = loom_vector_addi_result(op);
  IREE_RETURN_IF_ERROR(loom_vector_cmpi_build(
      builder, LOOM_VECTOR_CMPI_PREDICATE_ULT, magnitude, two, i32_lanes,
      loom_metal_decode_lanes(LOOM_SCALAR_TYPE_I1), location, &op));
  IREE_RETURN_IF_ERROR(
      loom_vector_select_build(builder, loom_vector_cmpi_result(op), subnormal,
                               normal, i32_lanes, location, &op));
  const loom_value_id_t unsigned_bits = loom_vector_select_result(op);

  IREE_RETURN_IF_ERROR(loom_vector_shli_build(builder, 0, codes, sign_shift,
                                              i32_lanes, location, &op));
  IREE_RETURN_IF_ERROR(
      loom_vector_andi_build(builder, loom_vector_shli_result(op), sign_mask,
                             i32_lanes, location, &op));
  IREE_RETURN_IF_ERROR(loom_vector_ori_build(builder, unsigned_bits,
                                             loom_vector_andi_result(op),
                                             i32_lanes, location, &op));
  IREE_RETURN_IF_ERROR(loom_vector_bitcast_build(
      builder, loom_vector_ori_result(op), i32_lanes,
      loom_metal_decode_lanes(LOOM_SCALAR_TYPE_F32), location, &op));
  *out_values = loom_vector_bitcast_result(op);
  return iree_ok_status();
}

iree_status_t loom_metal_legalize_vector_decode(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result) {
  (void)entry;
  *out_result = (loom_target_legalizer_result_t){
      .action = LOOM_TARGET_LEGALIZER_ACTION_NO_COMMENT,
  };
  loom_metal_decode_t decode = {0};
  if (!loom_metal_decode_match(context, op, &decode)) {
    return iree_ok_status();
  }

  loom_rewriter_t* rewriter = context->rewriter;
  loom_builder_set_before(&rewriter->builder, op);
  const loom_value_id_t checkpoint = loom_rewriter_value_checkpoint(rewriter);
  const loom_metal_decode_builder_t state = {
      .builder = &rewriter->builder,
      .location = op->location,
  };
  const loom_type_t f32_lanes = loom_metal_decode_lanes(LOOM_SCALAR_TYPE_F32);
  const uint32_t group_words =
      decode.schema.scale_group.element_count / LOOM_METAL_E2M1_WORD_ELEMENTS;
  loom_op_t* value_op = NULL;
  loom_value_id_t parts[LOOM_METAL_E2M1_MAX_WORDS];
  loom_value_id_t scales = LOOM_VALUE_ID_INVALID;
  for (uint32_t i = 0; i < decode.word_count; ++i) {
    loom_value_id_t word = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(
        loom_metal_decode_word(&state, decode.payload, i, &word));
    loom_value_id_t values = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_decode_e2m1(&state, word, &values));
    if (decode.scale != LOOM_VALUE_ID_INVALID) {
      if (i % group_words == 0) {
        IREE_RETURN_IF_ERROR(loom_metal_decode_scale(
            &state, &decode, i / group_words, &scales));
      }
      IREE_RETURN_IF_ERROR(loom_vector_mulf_build(state.builder, 0, values,
                                                  scales, f32_lanes,
                                                  state.location, &value_op));
      values = loom_vector_mulf_result(value_op);
    }
    if (decode.result_element_type != LOOM_SCALAR_TYPE_F32) {
      IREE_RETURN_IF_ERROR(loom_vector_fptrunc_build(
          state.builder, 0, values, f32_lanes,
          loom_metal_decode_lanes(decode.result_element_type), state.location,
          &value_op));
      values = loom_vector_fptrunc_result(value_op);
    }
    parts[i] = values;
  }
  loom_value_id_t result = parts[0];
  if (decode.word_count > 1) {
    IREE_RETURN_IF_ERROR(loom_vector_concat_build(
        state.builder, 0, parts, decode.word_count,
        loom_module_value_type(context->module, loom_vector_decode_result(op)),
        state.location, &value_op));
    result = loom_vector_concat_result(value_op);
  }
  IREE_RETURN_IF_ERROR(loom_rewriter_preserve_result_names_on_new_values(
      rewriter, op, &result, 1, checkpoint));
  IREE_RETURN_IF_ERROR(
      loom_rewriter_replace_all_uses_and_erase(rewriter, op, &result, 1));
  out_result->action = LOOM_TARGET_LEGALIZER_ACTION_REWRITTEN;
  return iree_ok_status();
}
