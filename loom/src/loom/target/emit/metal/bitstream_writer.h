// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// LLVM bitstream writer for Apple AIR emission.
//
// AIR is LLVM bitcode wrapped in the Darwin bitcode wrapper header. This file
// owns only the bitstream container layer described by the LLVM Bitcode File
// Format: a little-endian stream of 32-bit words holding fixed-width, VBR and
// char6 fields; blocks with backpatched word lengths; abbreviation definitions
// scoped to their block; and BLOCKINFO abbreviations that apply to every later
// block with the named id. Block ids, record codes and record layouts of the
// LLVM IR module belong to the module emitter built on top of this writer.
//
// Bits are packed starting at the least significant bit of each 32-bit word.
// Every emitted value is trusted compiler state: widths, abbreviation shapes
// and operand values are producer invariants checked only by debug assertions.
// Statuses report infrastructure failures: allocation and output lengths that
// exceed the 32-bit length fields of the container.
//
// Typical use:
//   loom_metal_bitstream_writer_t writer;
//   loom_metal_bitstream_writer_initialize(allocator, &writer);
//   loom_metal_bitstream_emit_wrapper_header_placeholder(&writer);
//   loom_metal_bitstream_emit_magic(&writer);
//   loom_metal_bitstream_enter_subblock(&writer, block_id, 3);
//   ... records ...
//   loom_metal_bitstream_exit_block(&writer);
//   loom_metal_bitstream_finalize_wrapper(&writer, cpu_type);
//   loom_metal_bitstream_writer_release_contents(&writer, &contents);
//   loom_metal_bitstream_writer_deinitialize(&writer);

#ifndef LOOM_TARGET_EMIT_METAL_BITSTREAM_WRITER_H_
#define LOOM_TARGET_EMIT_METAL_BITSTREAM_WRITER_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Container constants
//===----------------------------------------------------------------------===//

// Abbreviation ids with fixed meaning in every block.
enum {
  LOOM_METAL_BITSTREAM_ABBREV_ID_END_BLOCK = 0,
  LOOM_METAL_BITSTREAM_ABBREV_ID_ENTER_SUBBLOCK = 1,
  LOOM_METAL_BITSTREAM_ABBREV_ID_DEFINE_ABBREV = 2,
  LOOM_METAL_BITSTREAM_ABBREV_ID_UNABBREV_RECORD = 3,
  // First id assigned to BLOCKINFO and DEFINE_ABBREV abbreviations.
  LOOM_METAL_BITSTREAM_ABBREV_ID_FIRST_APPLICATION = 4,
};

// Block id reserved for the BLOCKINFO block.
#define LOOM_METAL_BITSTREAM_BLOCKINFO_BLOCK_ID 0u

// BLOCKINFO record selecting the block id later abbreviations apply to.
#define LOOM_METAL_BITSTREAM_BLOCKINFO_CODE_SETBID 1u

// Abbreviation id width of the outermost stream scope.
#define LOOM_METAL_BITSTREAM_TOP_LEVEL_ABBREV_WIDTH 2u

// Darwin bitcode wrapper: five little-endian u32 fields
// {magic, version, offset, size, cputype} preceding the 'BC' 0xC0DE stream.
#define LOOM_METAL_BITCODE_WRAPPER_MAGIC 0x0B17C0DEu
#define LOOM_METAL_BITCODE_WRAPPER_HEADER_SIZE 20u

// Wrapped files are zero padded to this byte multiple after the stream. The
// wrapper size field excludes the padding.
#define LOOM_METAL_BITCODE_WRAPPER_FILE_ALIGNMENT 16u

//===----------------------------------------------------------------------===//
// Abbreviations
//===----------------------------------------------------------------------===//

// Operand encodings of an abbreviation. Fixed through Blob carry their 3-bit
// bitstream encoding values; Literal is encoded by its own leading flag bit.
typedef enum loom_metal_bitstream_abbrev_op_kind_e {
  // Constant |value| that the record operand must equal; emits no bits.
  LOOM_METAL_BITSTREAM_ABBREV_OP_LITERAL = 0,
  // Fixed-width field of |value| bits in [0, 32].
  LOOM_METAL_BITSTREAM_ABBREV_OP_FIXED = 1,
  // Variable bit-rate field with |value|-bit chunks in [2, 32].
  LOOM_METAL_BITSTREAM_ABBREV_OP_VBR = 2,
  // VBR6 element count followed by every remaining record operand encoded with
  // the next (final) scalar operand of the abbreviation.
  LOOM_METAL_BITSTREAM_ABBREV_OP_ARRAY = 3,
  // 6-bit character from [a-zA-Z0-9._].
  LOOM_METAL_BITSTREAM_ABBREV_OP_CHAR6 = 4,
  // VBR6 byte count, word alignment, raw bytes, word alignment. Must be the
  // final operand; its bytes come from the record's blob argument.
  LOOM_METAL_BITSTREAM_ABBREV_OP_BLOB = 5,
} loom_metal_bitstream_abbrev_op_kind_t;

// One operand of an abbreviation definition.
typedef struct loom_metal_bitstream_abbrev_op_t {
  // Encoding of the operand.
  loom_metal_bitstream_abbrev_op_kind_t kind;
  // Literal value for LITERAL, bit or chunk width for FIXED and VBR, otherwise
  // zero.
  uint64_t value;
} loom_metal_bitstream_abbrev_op_t;

static inline loom_metal_bitstream_abbrev_op_t
loom_metal_bitstream_abbrev_op_literal(uint64_t value) {
  loom_metal_bitstream_abbrev_op_t op = {LOOM_METAL_BITSTREAM_ABBREV_OP_LITERAL,
                                         value};
  return op;
}

static inline loom_metal_bitstream_abbrev_op_t
loom_metal_bitstream_abbrev_op_fixed(uint32_t bit_width) {
  loom_metal_bitstream_abbrev_op_t op = {LOOM_METAL_BITSTREAM_ABBREV_OP_FIXED,
                                         bit_width};
  return op;
}

static inline loom_metal_bitstream_abbrev_op_t
loom_metal_bitstream_abbrev_op_vbr(uint32_t chunk_width) {
  loom_metal_bitstream_abbrev_op_t op = {LOOM_METAL_BITSTREAM_ABBREV_OP_VBR,
                                         chunk_width};
  return op;
}

static inline loom_metal_bitstream_abbrev_op_t
loom_metal_bitstream_abbrev_op_array(void) {
  loom_metal_bitstream_abbrev_op_t op = {LOOM_METAL_BITSTREAM_ABBREV_OP_ARRAY,
                                         0};
  return op;
}

static inline loom_metal_bitstream_abbrev_op_t
loom_metal_bitstream_abbrev_op_char6(void) {
  loom_metal_bitstream_abbrev_op_t op = {LOOM_METAL_BITSTREAM_ABBREV_OP_CHAR6,
                                         0};
  return op;
}

static inline loom_metal_bitstream_abbrev_op_t
loom_metal_bitstream_abbrev_op_blob(void) {
  loom_metal_bitstream_abbrev_op_t op = {LOOM_METAL_BITSTREAM_ABBREV_OP_BLOB,
                                         0};
  return op;
}

// Returns true when |c| is representable as a char6 field.
static inline bool loom_metal_bitstream_is_char6(uint64_t c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
         (c >= '0' && c <= '9') || c == '.' || c == '_';
}

// Returns the char6 code of |c|. Requires loom_metal_bitstream_is_char6(c).
static inline uint32_t loom_metal_bitstream_char6_encode(uint64_t c) {
  if (c >= 'a' && c <= 'z') {
    return (uint32_t)(c - 'a');
  }
  if (c >= 'A' && c <= 'Z') {
    return (uint32_t)(c - 'A') + 26;
  }
  if (c >= '0' && c <= '9') {
    return (uint32_t)(c - '0') + 52;
  }
  return c == '.' ? 62 : 63;
}

//===----------------------------------------------------------------------===//
// Writer
//===----------------------------------------------------------------------===//

// Abbreviation visible in the current block. Operands live in the writer's
// local operand pool or, for BLOCKINFO abbreviations, in its BLOCKINFO pool.
typedef struct loom_metal_bitstream_abbrev_ref_t {
  // First operand index within the selected pool.
  uint32_t op_offset;
  // Number of operands, including an ARRAY element operand.
  uint32_t op_count;
  // True when the operands live in |blockinfo_ops|.
  bool is_blockinfo;
} loom_metal_bitstream_abbrev_ref_t;

// Abbreviation registered through BLOCKINFO for every later block |block_id|.
typedef struct loom_metal_bitstream_blockinfo_abbrev_t {
  // Block id the abbreviation applies to.
  uint32_t block_id;
  // First operand index within |blockinfo_ops|.
  uint32_t op_offset;
  // Number of operands.
  uint32_t op_count;
} loom_metal_bitstream_blockinfo_abbrev_t;

// Open block awaiting END_BLOCK.
typedef struct loom_metal_bitstream_scope_t {
  // Block id passed to ENTER_SUBBLOCK.
  uint32_t block_id;
  // Abbreviation id width restored at END_BLOCK.
  uint32_t outer_abbrev_width;
  // Byte offset of the block length word in the writer's data.
  iree_host_size_t length_word_offset;
  // First entry of |abbrevs| owned by this block.
  iree_host_size_t abbrev_base;
  // First entry of |ops| owned by this block.
  iree_host_size_t op_base;
} loom_metal_bitstream_scope_t;

typedef struct loom_metal_bitstream_writer_t {
  // Allocator owning all storage below.
  iree_allocator_t allocator;

  // Completed little-endian words. |data_length| is a multiple of 4.
  uint8_t* data;
  // Number of initialized bytes in |data|.
  iree_host_size_t data_length;
  // Allocated byte capacity of |data|.
  iree_host_size_t data_capacity;
  // Bits of the partially filled word, packed from bit 0.
  uint32_t current_word;
  // Number of valid bits in |current_word|, in [0, 31].
  uint32_t current_bit_count;

  // Abbreviation id width of the innermost open scope.
  uint32_t abbrev_width;
  // Block id selected by the last SETBID of the open BLOCKINFO block, or
  // UINT32_MAX when none has been emitted.
  uint32_t blockinfo_current_block_id;

  // Open blocks, outermost first.
  loom_metal_bitstream_scope_t* scopes;
  iree_host_size_t scope_count;
  iree_host_size_t scope_capacity;

  // Abbreviations visible in the open blocks. Each block owns the suffix
  // beginning at its |abbrev_base|: BLOCKINFO abbreviations first, then local
  // definitions in order.
  loom_metal_bitstream_abbrev_ref_t* abbrevs;
  iree_host_size_t abbrev_count;
  iree_host_size_t abbrev_capacity;

  // Operands of abbreviations defined locally in the open blocks.
  loom_metal_bitstream_abbrev_op_t* ops;
  iree_host_size_t op_count;
  iree_host_size_t op_capacity;

  // Abbreviations registered through BLOCKINFO, in definition order.
  loom_metal_bitstream_blockinfo_abbrev_t* blockinfo_abbrevs;
  iree_host_size_t blockinfo_abbrev_count;
  iree_host_size_t blockinfo_abbrev_capacity;

  // Operands of BLOCKINFO abbreviations.
  loom_metal_bitstream_abbrev_op_t* blockinfo_ops;
  iree_host_size_t blockinfo_op_count;
  iree_host_size_t blockinfo_op_capacity;
} loom_metal_bitstream_writer_t;

// Initializes |out_writer| as an empty top-level stream with allocator-owned
// storage.
void loom_metal_bitstream_writer_initialize(
    iree_allocator_t allocator, loom_metal_bitstream_writer_t* out_writer);

// Releases storage owned by |writer|. Safe to call on a zero-initialized
// writer.
void loom_metal_bitstream_writer_deinitialize(
    loom_metal_bitstream_writer_t* writer);

// Returns the number of bits emitted so far. Positions of 32-bit aligned fields
// divided by 32 are the word offsets used by LLVM offset records.
uint64_t loom_metal_bitstream_writer_bit_position(
    const loom_metal_bitstream_writer_t* writer);

// Returns the completed stream. Requires no open block and a 32-bit aligned
// position, which holds after the outermost END_BLOCK. The span is owned by
// |writer| and valid until its next mutation.
iree_const_byte_span_t loom_metal_bitstream_writer_contents(
    const loom_metal_bitstream_writer_t* writer);

// Transfers the completed stream to the caller with the same preconditions as
// loom_metal_bitstream_writer_contents. The data is owned by the writer's
// allocator, suitable for iree_byte_sequence_create_from_span_move, and the
// writer returns to its initialized state.
void loom_metal_bitstream_writer_release_contents(
    loom_metal_bitstream_writer_t* writer, iree_byte_span_t* out_contents);

//===----------------------------------------------------------------------===//
// Fields
//===----------------------------------------------------------------------===//

// Emits the low |bit_width| bits of |value|, |bit_width| in [0, 64]. Bits of
// |value| above |bit_width| must be zero.
iree_status_t loom_metal_bitstream_emit_fixed(
    loom_metal_bitstream_writer_t* writer, uint64_t value, uint32_t bit_width);

// Emits |value| as VBR with |chunk_width|-bit chunks, |chunk_width| in [2, 32].
iree_status_t loom_metal_bitstream_emit_vbr(
    loom_metal_bitstream_writer_t* writer, uint64_t value,
    uint32_t chunk_width);

// Emits the char6 code of |c|. Requires loom_metal_bitstream_is_char6(c).
iree_status_t loom_metal_bitstream_emit_char6(
    loom_metal_bitstream_writer_t* writer, char c);

// Emits zero bits up to the next 32-bit boundary.
iree_status_t loom_metal_bitstream_align_to_word(
    loom_metal_bitstream_writer_t* writer);

// Emits |bytes| verbatim. Requires a byte-aligned position.
iree_status_t loom_metal_bitstream_emit_bytes(
    loom_metal_bitstream_writer_t* writer, iree_const_byte_span_t bytes);

// Overwrites the 32 bits beginning at |bit_position| with |value|. The range
// must lie entirely within the bits already emitted; it may be unaligned and
// may extend into the partially filled word.
void loom_metal_bitstream_backpatch_u32(loom_metal_bitstream_writer_t* writer,
                                        uint64_t bit_position, uint32_t value);

//===----------------------------------------------------------------------===//
// Blocks and records
//===----------------------------------------------------------------------===//

// Emits ENTER_SUBBLOCK for |block_id| with ids of |abbrev_width| bits in
// [2, 32], aligns, and reserves the block length word. BLOCKINFO abbreviations
// already registered for |block_id| become the block's first abbreviations.
// Entering LOOM_METAL_BITSTREAM_BLOCKINFO_BLOCK_ID opens a BLOCKINFO block
// whose abbreviations are defined with loom_metal_bitstream_define_blockinfo_
// abbrev.
iree_status_t loom_metal_bitstream_enter_subblock(
    loom_metal_bitstream_writer_t* writer, uint32_t block_id,
    uint32_t abbrev_width);

// Emits END_BLOCK for the innermost open block, aligns, writes the block's
// word length, and discards the abbreviations visible only inside it.
iree_status_t loom_metal_bitstream_exit_block(
    loom_metal_bitstream_writer_t* writer);

// Emits DEFINE_ABBREV in the innermost scope, which must not be a BLOCKINFO
// block, and returns the id records in this scope use for it. |ops| is copied.
//
// Shape requirements: at least one operand; ARRAY is the second-to-last operand
// and is followed by a FIXED, VBR or CHAR6 element operand; BLOB is the last
// operand; at most one ARRAY or BLOB.
iree_status_t loom_metal_bitstream_define_abbrev(
    loom_metal_bitstream_writer_t* writer,
    const loom_metal_bitstream_abbrev_op_t* ops, iree_host_size_t op_count,
    uint32_t* out_abbrev_id);

// Emits SETBID when |block_id| differs from the current BLOCKINFO selection,
// then DEFINE_ABBREV, registering the abbreviation for every block |block_id|
// entered afterwards. The innermost open block must be BLOCKINFO. Returns the
// id records inside such blocks use for it. |ops| is copied and follows the
// define_abbrev shape requirements.
iree_status_t loom_metal_bitstream_define_blockinfo_abbrev(
    loom_metal_bitstream_writer_t* writer, uint32_t block_id,
    const loom_metal_bitstream_abbrev_op_t* ops, iree_host_size_t op_count,
    uint32_t* out_abbrev_id);

// Emits UNABBREV_RECORD: VBR6 |code|, VBR6 |value_count|, and each value as
// VBR6.
iree_status_t loom_metal_bitstream_emit_record(
    loom_metal_bitstream_writer_t* writer, uint32_t code,
    const uint64_t* values, iree_host_size_t value_count);

// Emits a record through |abbrev_id| visible in the innermost scope. The
// abbreviation's operands consume the sequence [code, values...]: each LITERAL,
// FIXED, VBR and CHAR6 operand consumes one entry (LITERAL entries must equal
// the literal), an ARRAY consumes every remaining entry, and a BLOB consumes
// none and emits |blob|. Without an ARRAY, the sequence length must equal the
// number of scalar operands. |blob| must be empty unless the abbreviation ends
// with BLOB.
iree_status_t loom_metal_bitstream_emit_abbrev_record(
    loom_metal_bitstream_writer_t* writer, uint32_t abbrev_id, uint32_t code,
    const uint64_t* values, iree_host_size_t value_count,
    iree_const_byte_span_t blob);

//===----------------------------------------------------------------------===//
// File framing
//===----------------------------------------------------------------------===//

// Emits the bitcode magic 'B', 'C', 0x0, 0xC, 0xE, 0xD (bytes 42 43 C0 DE).
iree_status_t loom_metal_bitstream_emit_magic(
    loom_metal_bitstream_writer_t* writer);

// Encodes a Darwin bitcode wrapper header into |out_header|.
void loom_metal_bitcode_wrapper_header_encode(
    uint32_t offset, uint32_t size, uint32_t cpu_type,
    uint8_t out_header[LOOM_METAL_BITCODE_WRAPPER_HEADER_SIZE]);

// Reserves the wrapper header at the start of an empty stream.
iree_status_t loom_metal_bitstream_emit_wrapper_header_placeholder(
    loom_metal_bitstream_writer_t* writer);

// Completes a stream begun with the wrapper placeholder: writes the header with
// offset LOOM_METAL_BITCODE_WRAPPER_HEADER_SIZE, the stream size in bytes and
// |cpu_type|, then zero pads to LOOM_METAL_BITCODE_WRAPPER_FILE_ALIGNMENT.
// Requires no open block and a 32-bit aligned position.
iree_status_t loom_metal_bitstream_finalize_wrapper(
    loom_metal_bitstream_writer_t* writer, uint32_t cpu_type);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_EMIT_METAL_BITSTREAM_WRITER_H_
