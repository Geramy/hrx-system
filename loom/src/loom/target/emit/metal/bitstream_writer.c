// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/metal/bitstream_writer.h"

#include <string.h>

// Upper bound on the bits one operand occupies under any encoding: a 64-bit
// value in VBR2 takes 64 chunks of 2 bits.
#define LOOM_METAL_BITSTREAM_MAX_FIELD_BITS 128u

// Every public emitter reserves its worst-case storage before writing, so a
// failed call leaves the writer unchanged and the put helpers cannot fail.

//===----------------------------------------------------------------------===//
// Storage
//===----------------------------------------------------------------------===//

void loom_metal_bitstream_writer_initialize(
    iree_allocator_t allocator, loom_metal_bitstream_writer_t* out_writer) {
  *out_writer = (loom_metal_bitstream_writer_t){
      .allocator = allocator,
      .abbrev_width = LOOM_METAL_BITSTREAM_TOP_LEVEL_ABBREV_WIDTH,
      .blockinfo_current_block_id = UINT32_MAX,
  };
}

void loom_metal_bitstream_writer_deinitialize(
    loom_metal_bitstream_writer_t* writer) {
  if (!writer) {
    return;
  }
  iree_allocator_free(writer->allocator, writer->data);
  iree_allocator_free(writer->allocator, writer->scopes);
  iree_allocator_free(writer->allocator, writer->abbrevs);
  iree_allocator_free(writer->allocator, writer->ops);
  iree_allocator_free(writer->allocator, writer->blockinfo_abbrevs);
  iree_allocator_free(writer->allocator, writer->blockinfo_ops);
  *writer = (loom_metal_bitstream_writer_t){0};
}

static iree_status_t loom_metal_bitstream_reserve_elements(
    iree_allocator_t allocator, iree_host_size_t minimum_capacity,
    iree_host_size_t element_size, iree_host_size_t* inout_capacity,
    void** inout_ptr) {
  if (minimum_capacity <= *inout_capacity) {
    return iree_ok_status();
  }
  return iree_allocator_grow_array(allocator, minimum_capacity, element_size,
                                   inout_capacity, inout_ptr);
}

static iree_status_t loom_metal_bitstream_reserve_count(
    iree_allocator_t allocator, iree_host_size_t count,
    iree_host_size_t additional_count, iree_host_size_t element_size,
    iree_host_size_t* inout_capacity, void** inout_ptr) {
  iree_host_size_t minimum_capacity = 0;
  if (!iree_host_size_checked_add(count, additional_count, &minimum_capacity)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "bitstream table length overflow");
  }
  return loom_metal_bitstream_reserve_elements(
      allocator, minimum_capacity, element_size, inout_capacity, inout_ptr);
}

// Ensures |data| can hold |bit_count| more bits, including the partial word.
static iree_status_t loom_metal_bitstream_reserve_bits(
    loom_metal_bitstream_writer_t* writer, uint64_t bit_count) {
  if (bit_count > UINT64_MAX - 64) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "bitstream length overflow");
  }
  const uint64_t byte_count =
      ((writer->current_bit_count + bit_count + 31) / 32) * 4;
  iree_host_size_t minimum_capacity = 0;
  if (byte_count > IREE_HOST_SIZE_MAX ||
      !iree_host_size_checked_add(writer->data_length,
                                  (iree_host_size_t)byte_count,
                                  &minimum_capacity)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "bitstream length overflow");
  }
  return loom_metal_bitstream_reserve_elements(
      writer->allocator, iree_max(minimum_capacity, (iree_host_size_t)256), 1,
      &writer->data_capacity, (void**)&writer->data);
}

// Bounds a record of |value_count| operands plus code, length and blob framing.
static iree_status_t loom_metal_bitstream_reserve_record(
    loom_metal_bitstream_writer_t* writer, iree_host_size_t value_count,
    iree_host_size_t blob_length) {
  const uint64_t quarter = UINT64_MAX / 4;
  if ((uint64_t)value_count >
          quarter / LOOM_METAL_BITSTREAM_MAX_FIELD_BITS - 4 ||
      (uint64_t)blob_length > quarter / 8) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "bitstream record length overflow");
  }
  const uint64_t bit_count =
      writer->abbrev_width +
      ((uint64_t)value_count + 4) * LOOM_METAL_BITSTREAM_MAX_FIELD_BITS +
      (uint64_t)blob_length * 8 + 64;
  return loom_metal_bitstream_reserve_bits(writer, bit_count);
}

//===----------------------------------------------------------------------===//
// Bit cursor
//===----------------------------------------------------------------------===//

static inline void loom_metal_bitstream_store_word(
    loom_metal_bitstream_writer_t* writer, uint32_t word) {
  IREE_ASSERT_LE(writer->data_length + 4, writer->data_capacity);
  uint8_t* target = writer->data + writer->data_length;
  target[0] = (uint8_t)word;
  target[1] = (uint8_t)(word >> 8);
  target[2] = (uint8_t)(word >> 16);
  target[3] = (uint8_t)(word >> 24);
  writer->data_length += 4;
}

// Appends the low |bit_width| bits of |value|, |bit_width| in [0, 32].
static inline void loom_metal_bitstream_put32(
    loom_metal_bitstream_writer_t* writer, uint32_t value, uint32_t bit_width) {
  IREE_ASSERT_LE(bit_width, 32u);
  IREE_ASSERT(bit_width == 32 || (value >> bit_width) == 0);
  uint64_t accumulator = (uint64_t)writer->current_word |
                         ((uint64_t)value << writer->current_bit_count);
  uint32_t bit_count = writer->current_bit_count + bit_width;
  if (bit_count >= 32) {
    loom_metal_bitstream_store_word(writer, (uint32_t)accumulator);
    accumulator >>= 32;
    bit_count -= 32;
  }
  writer->current_word = (uint32_t)accumulator;
  writer->current_bit_count = bit_count;
}

static inline void loom_metal_bitstream_put_fixed(
    loom_metal_bitstream_writer_t* writer, uint64_t value, uint32_t bit_width) {
  IREE_ASSERT_LE(bit_width, 64u);
  IREE_ASSERT(bit_width == 64 || (value >> bit_width) == 0);
  if (bit_width > 32) {
    loom_metal_bitstream_put32(writer, (uint32_t)value, 32);
    loom_metal_bitstream_put32(writer, (uint32_t)(value >> 32), bit_width - 32);
  } else {
    loom_metal_bitstream_put32(writer, (uint32_t)value, bit_width);
  }
}

static inline void loom_metal_bitstream_put_vbr(
    loom_metal_bitstream_writer_t* writer, uint64_t value,
    uint32_t chunk_width) {
  IREE_ASSERT(chunk_width >= 2 && chunk_width <= 32);
  const uint32_t payload_width = chunk_width - 1;
  const uint64_t continuation = (uint64_t)1 << payload_width;
  while (value >= continuation) {
    loom_metal_bitstream_put32(
        writer, (uint32_t)((value & (continuation - 1)) | continuation),
        chunk_width);
    value >>= payload_width;
  }
  loom_metal_bitstream_put32(writer, (uint32_t)value, chunk_width);
}

static inline void loom_metal_bitstream_put_align(
    loom_metal_bitstream_writer_t* writer) {
  if (writer->current_bit_count != 0) {
    loom_metal_bitstream_store_word(writer, writer->current_word);
    writer->current_word = 0;
    writer->current_bit_count = 0;
  }
}

static void loom_metal_bitstream_put_bytes(
    loom_metal_bitstream_writer_t* writer, const uint8_t* bytes,
    iree_host_size_t byte_count) {
  IREE_ASSERT_EQ(writer->current_bit_count % 8, 0u);
  while (byte_count != 0 && writer->current_bit_count != 0) {
    loom_metal_bitstream_put32(writer, *bytes++, 8);
    --byte_count;
  }
  const iree_host_size_t word_byte_count = byte_count & ~(iree_host_size_t)3;
  if (word_byte_count != 0) {
    IREE_ASSERT_LE(writer->data_length + word_byte_count,
                   writer->data_capacity);
    memcpy(writer->data + writer->data_length, bytes, word_byte_count);
    writer->data_length += word_byte_count;
    bytes += word_byte_count;
    byte_count -= word_byte_count;
  }
  while (byte_count != 0) {
    loom_metal_bitstream_put32(writer, *bytes++, 8);
    --byte_count;
  }
}

uint64_t loom_metal_bitstream_writer_bit_position(
    const loom_metal_bitstream_writer_t* writer) {
  return (uint64_t)writer->data_length * 8 + writer->current_bit_count;
}

iree_status_t loom_metal_bitstream_emit_fixed(
    loom_metal_bitstream_writer_t* writer, uint64_t value, uint32_t bit_width) {
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_bits(writer, bit_width));
  loom_metal_bitstream_put_fixed(writer, value, bit_width);
  return iree_ok_status();
}

iree_status_t loom_metal_bitstream_emit_vbr(
    loom_metal_bitstream_writer_t* writer, uint64_t value,
    uint32_t chunk_width) {
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_bits(
      writer, LOOM_METAL_BITSTREAM_MAX_FIELD_BITS));
  loom_metal_bitstream_put_vbr(writer, value, chunk_width);
  return iree_ok_status();
}

iree_status_t loom_metal_bitstream_emit_char6(
    loom_metal_bitstream_writer_t* writer, char c) {
  IREE_ASSERT(loom_metal_bitstream_is_char6((unsigned char)c));
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_bits(writer, 6));
  loom_metal_bitstream_put32(
      writer, loom_metal_bitstream_char6_encode((unsigned char)c), 6);
  return iree_ok_status();
}

iree_status_t loom_metal_bitstream_align_to_word(
    loom_metal_bitstream_writer_t* writer) {
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_bits(writer, 32));
  loom_metal_bitstream_put_align(writer);
  return iree_ok_status();
}

iree_status_t loom_metal_bitstream_emit_bytes(
    loom_metal_bitstream_writer_t* writer, iree_const_byte_span_t bytes) {
  if ((uint64_t)bytes.data_length > UINT64_MAX / 16) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "bitstream length overflow");
  }
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_bits(
      writer, (uint64_t)bytes.data_length * 8));
  loom_metal_bitstream_put_bytes(writer, bytes.data, bytes.data_length);
  return iree_ok_status();
}

void loom_metal_bitstream_backpatch_u32(loom_metal_bitstream_writer_t* writer,
                                        uint64_t bit_position, uint32_t value) {
  IREE_ASSERT_LE(bit_position + 32,
                 loom_metal_bitstream_writer_bit_position(writer));
  uint32_t remaining_bits = 32;
  while (remaining_bits != 0) {
    const iree_host_size_t byte_index = (iree_host_size_t)(bit_position / 8);
    const uint32_t shift = (uint32_t)(bit_position % 8);
    const uint32_t bit_count = iree_min(8 - shift, remaining_bits);
    const uint32_t field_mask = (1u << bit_count) - 1;
    const uint32_t mask = field_mask << shift;
    const uint32_t bits = (value & field_mask) << shift;
    if (byte_index < writer->data_length) {
      writer->data[byte_index] =
          (uint8_t)((writer->data[byte_index] & ~mask) | bits);
    } else {
      const uint32_t word_shift =
          (uint32_t)(byte_index - writer->data_length) * 8;
      writer->current_word =
          (writer->current_word & ~(mask << word_shift)) | (bits << word_shift);
    }
    bit_position += bit_count;
    value >>= bit_count;
    remaining_bits -= bit_count;
  }
}

//===----------------------------------------------------------------------===//
// Contents and framing
//===----------------------------------------------------------------------===//

iree_const_byte_span_t loom_metal_bitstream_writer_contents(
    const loom_metal_bitstream_writer_t* writer) {
  IREE_ASSERT_EQ(writer->scope_count, 0u);
  IREE_ASSERT_EQ(writer->current_bit_count, 0u);
  return iree_make_const_byte_span(writer->data, writer->data_length);
}

void loom_metal_bitstream_writer_release_contents(
    loom_metal_bitstream_writer_t* writer, iree_byte_span_t* out_contents) {
  IREE_ASSERT_EQ(writer->scope_count, 0u);
  IREE_ASSERT_EQ(writer->current_bit_count, 0u);
  *out_contents = iree_make_byte_span(writer->data, writer->data_length);
  writer->data = NULL;
  const iree_allocator_t allocator = writer->allocator;
  loom_metal_bitstream_writer_deinitialize(writer);
  loom_metal_bitstream_writer_initialize(allocator, writer);
}

iree_status_t loom_metal_bitstream_emit_magic(
    loom_metal_bitstream_writer_t* writer) {
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_bits(writer, 32));
  loom_metal_bitstream_put32(writer, 'B', 8);
  loom_metal_bitstream_put32(writer, 'C', 8);
  loom_metal_bitstream_put32(writer, 0x0, 4);
  loom_metal_bitstream_put32(writer, 0xC, 4);
  loom_metal_bitstream_put32(writer, 0xE, 4);
  loom_metal_bitstream_put32(writer, 0xD, 4);
  return iree_ok_status();
}

static void loom_metal_bitstream_store_u32_le(uint8_t* target, uint32_t value) {
  target[0] = (uint8_t)value;
  target[1] = (uint8_t)(value >> 8);
  target[2] = (uint8_t)(value >> 16);
  target[3] = (uint8_t)(value >> 24);
}

void loom_metal_bitcode_wrapper_header_encode(
    uint32_t offset, uint32_t size, uint32_t cpu_type,
    uint8_t out_header[LOOM_METAL_BITCODE_WRAPPER_HEADER_SIZE]) {
  loom_metal_bitstream_store_u32_le(out_header + 0,
                                    LOOM_METAL_BITCODE_WRAPPER_MAGIC);
  loom_metal_bitstream_store_u32_le(out_header + 4, 0);
  loom_metal_bitstream_store_u32_le(out_header + 8, offset);
  loom_metal_bitstream_store_u32_le(out_header + 12, size);
  loom_metal_bitstream_store_u32_le(out_header + 16, cpu_type);
}

iree_status_t loom_metal_bitstream_emit_wrapper_header_placeholder(
    loom_metal_bitstream_writer_t* writer) {
  IREE_ASSERT_EQ(loom_metal_bitstream_writer_bit_position(writer), 0u);
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_bits(
      writer, LOOM_METAL_BITCODE_WRAPPER_HEADER_SIZE * 8));
  for (uint32_t i = 0; i < LOOM_METAL_BITCODE_WRAPPER_HEADER_SIZE / 4; ++i) {
    loom_metal_bitstream_put32(writer, 0, 32);
  }
  return iree_ok_status();
}

iree_status_t loom_metal_bitstream_finalize_wrapper(
    loom_metal_bitstream_writer_t* writer, uint32_t cpu_type) {
  IREE_ASSERT_EQ(writer->scope_count, 0u);
  IREE_ASSERT_EQ(writer->current_bit_count, 0u);
  IREE_ASSERT_GE(writer->data_length,
                 (iree_host_size_t)LOOM_METAL_BITCODE_WRAPPER_HEADER_SIZE);
  const iree_host_size_t stream_size =
      writer->data_length - LOOM_METAL_BITCODE_WRAPPER_HEADER_SIZE;
  iree_host_size_t file_size = 0;
  if ((uint64_t)stream_size > UINT32_MAX ||
      !iree_host_size_checked_align(writer->data_length,
                                    LOOM_METAL_BITCODE_WRAPPER_FILE_ALIGNMENT,
                                    &file_size)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "bitcode wrapper size exceeds 32 bits");
  }
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_bits(
      writer, (uint64_t)(file_size - writer->data_length) * 8));
  memset(writer->data + writer->data_length, 0,
         file_size - writer->data_length);
  writer->data_length = file_size;
  loom_metal_bitcode_wrapper_header_encode(
      LOOM_METAL_BITCODE_WRAPPER_HEADER_SIZE, (uint32_t)stream_size, cpu_type,
      writer->data);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Blocks
//===----------------------------------------------------------------------===//

static inline loom_metal_bitstream_scope_t* loom_metal_bitstream_current_scope(
    loom_metal_bitstream_writer_t* writer) {
  return writer->scope_count ? &writer->scopes[writer->scope_count - 1] : NULL;
}

iree_status_t loom_metal_bitstream_enter_subblock(
    loom_metal_bitstream_writer_t* writer, uint32_t block_id,
    uint32_t abbrev_width) {
  IREE_ASSERT(abbrev_width >= 2 && abbrev_width <= 32);
  iree_host_size_t inherited_count = 0;
  for (iree_host_size_t i = 0; i < writer->blockinfo_abbrev_count; ++i) {
    inherited_count += writer->blockinfo_abbrevs[i].block_id == block_id;
  }
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_count(
      writer->allocator, writer->scope_count, 1,
      sizeof(loom_metal_bitstream_scope_t), &writer->scope_capacity,
      (void**)&writer->scopes));
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_count(
      writer->allocator, writer->abbrev_count, inherited_count,
      sizeof(loom_metal_bitstream_abbrev_ref_t), &writer->abbrev_capacity,
      (void**)&writer->abbrevs));
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_bits(
      writer, writer->abbrev_width + 2 * LOOM_METAL_BITSTREAM_MAX_FIELD_BITS +
                  32 + 32));

  loom_metal_bitstream_put32(writer,
                             LOOM_METAL_BITSTREAM_ABBREV_ID_ENTER_SUBBLOCK,
                             writer->abbrev_width);
  loom_metal_bitstream_put_vbr(writer, block_id, 8);
  loom_metal_bitstream_put_vbr(writer, abbrev_width, 4);
  loom_metal_bitstream_put_align(writer);
  const iree_host_size_t length_word_offset = writer->data_length;
  loom_metal_bitstream_put32(writer, 0, 32);

  writer->scopes[writer->scope_count++] = (loom_metal_bitstream_scope_t){
      .block_id = block_id,
      .outer_abbrev_width = writer->abbrev_width,
      .length_word_offset = length_word_offset,
      .abbrev_base = writer->abbrev_count,
      .op_base = writer->op_count,
  };
  for (iree_host_size_t i = 0; i < writer->blockinfo_abbrev_count; ++i) {
    const loom_metal_bitstream_blockinfo_abbrev_t* blockinfo_abbrev =
        &writer->blockinfo_abbrevs[i];
    if (blockinfo_abbrev->block_id != block_id) {
      continue;
    }
    writer->abbrevs[writer->abbrev_count++] =
        (loom_metal_bitstream_abbrev_ref_t){
            .op_offset = blockinfo_abbrev->op_offset,
            .op_count = blockinfo_abbrev->op_count,
            .is_blockinfo = true,
        };
  }
  writer->abbrev_width = abbrev_width;
  if (block_id == LOOM_METAL_BITSTREAM_BLOCKINFO_BLOCK_ID) {
    writer->blockinfo_current_block_id = UINT32_MAX;
  }
  return iree_ok_status();
}

iree_status_t loom_metal_bitstream_exit_block(
    loom_metal_bitstream_writer_t* writer) {
  loom_metal_bitstream_scope_t* scope =
      loom_metal_bitstream_current_scope(writer);
  IREE_ASSERT(scope);
  const uint64_t end_byte_offset =
      (uint64_t)writer->data_length +
      ((writer->current_bit_count + writer->abbrev_width + 31) / 32) * 4;
  const uint64_t length_words =
      (end_byte_offset - (scope->length_word_offset + 4)) / 4;
  if (length_words > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "bitstream block length exceeds 32 bits");
  }
  IREE_RETURN_IF_ERROR(
      loom_metal_bitstream_reserve_bits(writer, writer->abbrev_width + 32));

  loom_metal_bitstream_put32(writer, LOOM_METAL_BITSTREAM_ABBREV_ID_END_BLOCK,
                             writer->abbrev_width);
  loom_metal_bitstream_put_align(writer);
  IREE_ASSERT_EQ((uint64_t)writer->data_length, end_byte_offset);
  loom_metal_bitstream_store_u32_le(writer->data + scope->length_word_offset,
                                    (uint32_t)length_words);

  writer->abbrev_width = scope->outer_abbrev_width;
  writer->abbrev_count = scope->abbrev_base;
  writer->op_count = scope->op_base;
  --writer->scope_count;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Abbreviations
//===----------------------------------------------------------------------===//

static bool loom_metal_bitstream_abbrev_scalar_is_valid(
    const loom_metal_bitstream_abbrev_op_t* op) {
  switch (op->kind) {
    case LOOM_METAL_BITSTREAM_ABBREV_OP_FIXED:
      return op->value <= 32;
    case LOOM_METAL_BITSTREAM_ABBREV_OP_VBR:
      return op->value >= 2 && op->value <= 32;
    case LOOM_METAL_BITSTREAM_ABBREV_OP_CHAR6:
      return true;
    default:
      return false;
  }
}

// Referenced only by debug assertions.
IREE_ATTRIBUTE_UNUSED static bool loom_metal_bitstream_abbrev_shape_is_valid(
    const loom_metal_bitstream_abbrev_op_t* ops, iree_host_size_t op_count) {
  if (op_count == 0) {
    return false;
  }
  for (iree_host_size_t i = 0; i < op_count; ++i) {
    switch (ops[i].kind) {
      case LOOM_METAL_BITSTREAM_ABBREV_OP_LITERAL:
        break;
      case LOOM_METAL_BITSTREAM_ABBREV_OP_ARRAY:
        if (i + 2 != op_count ||
            !loom_metal_bitstream_abbrev_scalar_is_valid(&ops[i + 1])) {
          return false;
        }
        return true;
      case LOOM_METAL_BITSTREAM_ABBREV_OP_BLOB:
        return i + 1 == op_count;
      default:
        if (!loom_metal_bitstream_abbrev_scalar_is_valid(&ops[i])) {
          return false;
        }
        break;
    }
  }
  return true;
}

// Reserves storage for DEFINE_ABBREV, optionally preceded by SETBID.
static iree_status_t loom_metal_bitstream_reserve_define_abbrev(
    loom_metal_bitstream_writer_t* writer, iree_host_size_t op_count) {
  if ((uint64_t)op_count >
      (UINT64_MAX / 4) / (LOOM_METAL_BITSTREAM_MAX_FIELD_BITS + 4) - 4) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "bitstream abbreviation length overflow");
  }
  return loom_metal_bitstream_reserve_bits(
      writer,
      2 * writer->abbrev_width +
          ((uint64_t)op_count + 4) * (LOOM_METAL_BITSTREAM_MAX_FIELD_BITS + 4));
}

static void loom_metal_bitstream_put_define_abbrev(
    loom_metal_bitstream_writer_t* writer,
    const loom_metal_bitstream_abbrev_op_t* ops, iree_host_size_t op_count) {
  loom_metal_bitstream_put32(writer,
                             LOOM_METAL_BITSTREAM_ABBREV_ID_DEFINE_ABBREV,
                             writer->abbrev_width);
  loom_metal_bitstream_put_vbr(writer, op_count, 5);
  for (iree_host_size_t i = 0; i < op_count; ++i) {
    const loom_metal_bitstream_abbrev_op_t* op = &ops[i];
    if (op->kind == LOOM_METAL_BITSTREAM_ABBREV_OP_LITERAL) {
      loom_metal_bitstream_put32(writer, 1, 1);
      loom_metal_bitstream_put_vbr(writer, op->value, 8);
      continue;
    }
    loom_metal_bitstream_put32(writer, 0, 1);
    loom_metal_bitstream_put32(writer, (uint32_t)op->kind, 3);
    if (op->kind == LOOM_METAL_BITSTREAM_ABBREV_OP_FIXED ||
        op->kind == LOOM_METAL_BITSTREAM_ABBREV_OP_VBR) {
      loom_metal_bitstream_put_vbr(writer, op->value, 5);
    }
  }
}

static iree_status_t loom_metal_bitstream_check_op_pool(
    iree_host_size_t pool_count, iree_host_size_t op_count) {
  if (op_count > UINT32_MAX || pool_count > UINT32_MAX - op_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "bitstream abbreviation table overflow");
  }
  return iree_ok_status();
}

iree_status_t loom_metal_bitstream_define_abbrev(
    loom_metal_bitstream_writer_t* writer,
    const loom_metal_bitstream_abbrev_op_t* ops, iree_host_size_t op_count,
    uint32_t* out_abbrev_id) {
  IREE_ASSERT(loom_metal_bitstream_abbrev_shape_is_valid(ops, op_count));
  loom_metal_bitstream_scope_t* scope =
      loom_metal_bitstream_current_scope(writer);
  IREE_ASSERT(!scope ||
              scope->block_id != LOOM_METAL_BITSTREAM_BLOCKINFO_BLOCK_ID);
  const iree_host_size_t abbrev_base = scope ? scope->abbrev_base : 0;
  const uint64_t abbrev_id = LOOM_METAL_BITSTREAM_ABBREV_ID_FIRST_APPLICATION +
                             (uint64_t)(writer->abbrev_count - abbrev_base);
  IREE_ASSERT_LT(abbrev_id, (uint64_t)1 << writer->abbrev_width);

  IREE_RETURN_IF_ERROR(
      loom_metal_bitstream_check_op_pool(writer->op_count, op_count));
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_count(
      writer->allocator, writer->op_count, op_count,
      sizeof(loom_metal_bitstream_abbrev_op_t), &writer->op_capacity,
      (void**)&writer->ops));
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_count(
      writer->allocator, writer->abbrev_count, 1,
      sizeof(loom_metal_bitstream_abbrev_ref_t), &writer->abbrev_capacity,
      (void**)&writer->abbrevs));
  IREE_RETURN_IF_ERROR(
      loom_metal_bitstream_reserve_define_abbrev(writer, op_count));

  loom_metal_bitstream_put_define_abbrev(writer, ops, op_count);
  writer->abbrevs[writer->abbrev_count++] = (loom_metal_bitstream_abbrev_ref_t){
      .op_offset = (uint32_t)writer->op_count,
      .op_count = (uint32_t)op_count,
      .is_blockinfo = false,
  };
  memcpy(writer->ops + writer->op_count, ops, op_count * sizeof(*ops));
  writer->op_count += op_count;
  *out_abbrev_id = (uint32_t)abbrev_id;
  return iree_ok_status();
}

iree_status_t loom_metal_bitstream_define_blockinfo_abbrev(
    loom_metal_bitstream_writer_t* writer, uint32_t block_id,
    const loom_metal_bitstream_abbrev_op_t* ops, iree_host_size_t op_count,
    uint32_t* out_abbrev_id) {
  IREE_ASSERT(loom_metal_bitstream_abbrev_shape_is_valid(ops, op_count));
  loom_metal_bitstream_scope_t* scope =
      loom_metal_bitstream_current_scope(writer);
  IREE_ASSERT(scope &&
              scope->block_id == LOOM_METAL_BITSTREAM_BLOCKINFO_BLOCK_ID);
  (void)scope;
  uint32_t abbrev_id = LOOM_METAL_BITSTREAM_ABBREV_ID_FIRST_APPLICATION;
  for (iree_host_size_t i = 0; i < writer->blockinfo_abbrev_count; ++i) {
    abbrev_id += writer->blockinfo_abbrevs[i].block_id == block_id;
  }

  IREE_RETURN_IF_ERROR(
      loom_metal_bitstream_check_op_pool(writer->blockinfo_op_count, op_count));
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_count(
      writer->allocator, writer->blockinfo_op_count, op_count,
      sizeof(loom_metal_bitstream_abbrev_op_t), &writer->blockinfo_op_capacity,
      (void**)&writer->blockinfo_ops));
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_count(
      writer->allocator, writer->blockinfo_abbrev_count, 1,
      sizeof(loom_metal_bitstream_blockinfo_abbrev_t),
      &writer->blockinfo_abbrev_capacity, (void**)&writer->blockinfo_abbrevs));
  IREE_RETURN_IF_ERROR(
      loom_metal_bitstream_reserve_define_abbrev(writer, op_count));

  if (writer->blockinfo_current_block_id != block_id) {
    loom_metal_bitstream_put32(writer,
                               LOOM_METAL_BITSTREAM_ABBREV_ID_UNABBREV_RECORD,
                               writer->abbrev_width);
    loom_metal_bitstream_put_vbr(writer,
                                 LOOM_METAL_BITSTREAM_BLOCKINFO_CODE_SETBID, 6);
    loom_metal_bitstream_put_vbr(writer, 1, 6);
    loom_metal_bitstream_put_vbr(writer, block_id, 6);
    writer->blockinfo_current_block_id = block_id;
  }
  loom_metal_bitstream_put_define_abbrev(writer, ops, op_count);
  writer->blockinfo_abbrevs[writer->blockinfo_abbrev_count++] =
      (loom_metal_bitstream_blockinfo_abbrev_t){
          .block_id = block_id,
          .op_offset = (uint32_t)writer->blockinfo_op_count,
          .op_count = (uint32_t)op_count,
      };
  memcpy(writer->blockinfo_ops + writer->blockinfo_op_count, ops,
         op_count * sizeof(*ops));
  writer->blockinfo_op_count += op_count;
  *out_abbrev_id = abbrev_id;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Records
//===----------------------------------------------------------------------===//

iree_status_t loom_metal_bitstream_emit_record(
    loom_metal_bitstream_writer_t* writer, uint32_t code,
    const uint64_t* values, iree_host_size_t value_count) {
  IREE_RETURN_IF_ERROR(
      loom_metal_bitstream_reserve_record(writer, value_count, 0));
  loom_metal_bitstream_put32(writer,
                             LOOM_METAL_BITSTREAM_ABBREV_ID_UNABBREV_RECORD,
                             writer->abbrev_width);
  loom_metal_bitstream_put_vbr(writer, code, 6);
  loom_metal_bitstream_put_vbr(writer, value_count, 6);
  for (iree_host_size_t i = 0; i < value_count; ++i) {
    loom_metal_bitstream_put_vbr(writer, values[i], 6);
  }
  return iree_ok_status();
}

static void loom_metal_bitstream_put_scalar(
    loom_metal_bitstream_writer_t* writer,
    const loom_metal_bitstream_abbrev_op_t* op, uint64_t value) {
  switch (op->kind) {
    case LOOM_METAL_BITSTREAM_ABBREV_OP_FIXED:
      loom_metal_bitstream_put_fixed(writer, value, (uint32_t)op->value);
      break;
    case LOOM_METAL_BITSTREAM_ABBREV_OP_VBR:
      loom_metal_bitstream_put_vbr(writer, value, (uint32_t)op->value);
      break;
    case LOOM_METAL_BITSTREAM_ABBREV_OP_CHAR6:
      IREE_ASSERT(loom_metal_bitstream_is_char6(value));
      loom_metal_bitstream_put32(writer,
                                 loom_metal_bitstream_char6_encode(value), 6);
      break;
    default:
      IREE_ASSERT_UNREACHABLE("abbreviation operand is not a scalar");
      break;
  }
}

iree_status_t loom_metal_bitstream_emit_abbrev_record(
    loom_metal_bitstream_writer_t* writer, uint32_t abbrev_id, uint32_t code,
    const uint64_t* values, iree_host_size_t value_count,
    iree_const_byte_span_t blob) {
  loom_metal_bitstream_scope_t* scope =
      loom_metal_bitstream_current_scope(writer);
  const iree_host_size_t abbrev_base = scope ? scope->abbrev_base : 0;
  IREE_ASSERT_GE(abbrev_id,
                 (uint32_t)LOOM_METAL_BITSTREAM_ABBREV_ID_FIRST_APPLICATION);
  const iree_host_size_t abbrev_index =
      abbrev_base + abbrev_id -
      LOOM_METAL_BITSTREAM_ABBREV_ID_FIRST_APPLICATION;
  IREE_ASSERT_LT(abbrev_index, writer->abbrev_count);
  IREE_ASSERT_LT((uint64_t)abbrev_id, (uint64_t)1 << writer->abbrev_width);
  const loom_metal_bitstream_abbrev_ref_t abbrev =
      writer->abbrevs[abbrev_index];
  const loom_metal_bitstream_abbrev_op_t* ops =
      (abbrev.is_blockinfo ? writer->blockinfo_ops : writer->ops) +
      abbrev.op_offset;

  IREE_RETURN_IF_ERROR(loom_metal_bitstream_reserve_record(writer, value_count,
                                                           blob.data_length));
  loom_metal_bitstream_put32(writer, abbrev_id, writer->abbrev_width);

  // Entry 0 of the operand sequence is |code|; entry i > 0 is values[i - 1].
  const iree_host_size_t entry_count = value_count + 1;
  iree_host_size_t entry = 0;
  bool emitted_blob = false;
  for (uint32_t op_index = 0; op_index < abbrev.op_count; ++op_index) {
    const loom_metal_bitstream_abbrev_op_t* op = &ops[op_index];
    switch (op->kind) {
      case LOOM_METAL_BITSTREAM_ABBREV_OP_LITERAL:
        IREE_ASSERT_LT(entry, entry_count);
        IREE_ASSERT_EQ(entry == 0 ? code : values[entry - 1], op->value);
        ++entry;
        break;
      case LOOM_METAL_BITSTREAM_ABBREV_OP_ARRAY: {
        const loom_metal_bitstream_abbrev_op_t* element_op = &ops[++op_index];
        loom_metal_bitstream_put_vbr(writer, entry_count - entry, 6);
        for (; entry < entry_count; ++entry) {
          loom_metal_bitstream_put_scalar(
              writer, element_op, entry == 0 ? code : values[entry - 1]);
        }
        break;
      }
      case LOOM_METAL_BITSTREAM_ABBREV_OP_BLOB:
        loom_metal_bitstream_put_vbr(writer, blob.data_length, 6);
        loom_metal_bitstream_put_align(writer);
        loom_metal_bitstream_put_bytes(writer, blob.data, blob.data_length);
        loom_metal_bitstream_put_align(writer);
        emitted_blob = true;
        break;
      default:
        IREE_ASSERT_LT(entry, entry_count);
        loom_metal_bitstream_put_scalar(writer, op,
                                        entry == 0 ? code : values[entry - 1]);
        ++entry;
        break;
    }
  }
  IREE_ASSERT_EQ(entry, entry_count);
  IREE_ASSERT(emitted_blob || blob.data_length == 0);
  (void)emitted_blob;
  return iree_ok_status();
}
