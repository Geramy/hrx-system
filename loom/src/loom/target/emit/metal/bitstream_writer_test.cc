// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/metal/bitstream_writer.h"

#include <cstdint>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace loom {
namespace {

using ::testing::ElementsAreArray;

class BitstreamWriterTest : public ::testing::Test {
 protected:
  BitstreamWriterTest() {
    loom_metal_bitstream_writer_initialize(iree_allocator_system(), &writer_);
  }
  ~BitstreamWriterTest() override {
    loom_metal_bitstream_writer_deinitialize(&writer_);
  }

  std::vector<uint8_t> Contents() {
    iree_const_byte_span_t contents =
        loom_metal_bitstream_writer_contents(&writer_);
    return std::vector<uint8_t>(contents.data,
                                contents.data + contents.data_length);
  }

  loom_metal_bitstream_writer_t writer_;
};

TEST_F(BitstreamWriterTest, FixedFieldsPackFromLeastSignificantBit) {
  IREE_ASSERT_OK(loom_metal_bitstream_emit_fixed(&writer_, 0x5, 3));
  IREE_ASSERT_OK(loom_metal_bitstream_emit_fixed(&writer_, 0x1F, 5));
  IREE_ASSERT_OK(loom_metal_bitstream_emit_fixed(&writer_, 0xABCD, 16));
  IREE_ASSERT_OK(loom_metal_bitstream_emit_fixed(&writer_, 0x12, 8));
  IREE_ASSERT_OK(
      loom_metal_bitstream_emit_fixed(&writer_, 0x0123456789ABCDEFull, 64));
  // A 32-bit field straddling a word boundary.
  IREE_ASSERT_OK(loom_metal_bitstream_emit_fixed(&writer_, 1, 1));
  IREE_ASSERT_OK(loom_metal_bitstream_emit_fixed(&writer_, 0xFFFFFFFFu, 32));
  EXPECT_EQ(loom_metal_bitstream_writer_bit_position(&writer_), 129u);
  IREE_ASSERT_OK(loom_metal_bitstream_align_to_word(&writer_));
  const uint8_t expected[] = {
      0xFD, 0xCD, 0xAB, 0x12,  // 101 | 11111, 0xABCD, 0x12
      0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01,  // 64-bit field
      0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0x00, 0x00, 0x00,  // 1 then 32 ones
  };
  EXPECT_THAT(Contents(), ElementsAreArray(expected));
}

TEST_F(BitstreamWriterTest, VbrSplitsIntoContinuationChunks) {
  // 9 in VBR3: chunks 0b101 (low bits 01, continue) and 0b010.
  IREE_ASSERT_OK(loom_metal_bitstream_emit_vbr(&writer_, 9, 3));
  IREE_ASSERT_OK(loom_metal_bitstream_align_to_word(&writer_));
  // 32 in VBR6: chunks 0b100000 and 0b000001.
  IREE_ASSERT_OK(loom_metal_bitstream_emit_vbr(&writer_, 32, 6));
  IREE_ASSERT_OK(loom_metal_bitstream_align_to_word(&writer_));
  // UINT64_MAX in VBR6: twelve all-ones chunks then 0b001111.
  IREE_ASSERT_OK(loom_metal_bitstream_emit_vbr(&writer_, UINT64_MAX, 6));
  EXPECT_EQ(loom_metal_bitstream_writer_bit_position(&writer_), 64u + 78u);
  IREE_ASSERT_OK(loom_metal_bitstream_align_to_word(&writer_));
  const uint8_t expected[] = {
      0x15, 0x00, 0x00, 0x00,  // VBR3(9)
      0x60, 0x00, 0x00, 0x00,  // VBR6(32)
      0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
      0xFF, 0xFF, 0xFF, 0x0F, 0x00, 0x00,  // VBR6(UINT64_MAX)
  };
  EXPECT_THAT(Contents(), ElementsAreArray(expected));
}

TEST_F(BitstreamWriterTest, Char6EncodesAlphabetBoundaries) {
  EXPECT_TRUE(loom_metal_bitstream_is_char6('_'));
  EXPECT_FALSE(loom_metal_bitstream_is_char6('-'));
  EXPECT_EQ(loom_metal_bitstream_char6_encode('a'), 0u);
  EXPECT_EQ(loom_metal_bitstream_char6_encode('A'), 26u);
  EXPECT_EQ(loom_metal_bitstream_char6_encode('0'), 52u);
  // 'a' = 0, 'Z' = 51, '.' = 62, '_' = 63.
  for (char c : {'a', 'Z', '.', '_'}) {
    IREE_ASSERT_OK(loom_metal_bitstream_emit_char6(&writer_, c));
  }
  IREE_ASSERT_OK(loom_metal_bitstream_align_to_word(&writer_));
  const uint8_t expected[] = {0xC0, 0xEC, 0xFF, 0x00};
  EXPECT_THAT(Contents(), ElementsAreArray(expected));
}

TEST_F(BitstreamWriterTest, RawBytesFollowPartialWord) {
  IREE_ASSERT_OK(loom_metal_bitstream_emit_fixed(&writer_, 0xAA, 8));
  const uint8_t bytes[] = {1, 2, 3, 4, 5, 6};
  IREE_ASSERT_OK(loom_metal_bitstream_emit_bytes(
      &writer_, iree_make_const_byte_span(bytes, sizeof(bytes))));
  IREE_ASSERT_OK(loom_metal_bitstream_align_to_word(&writer_));
  const uint8_t expected[] = {0xAA, 1, 2, 3, 4, 5, 6, 0};
  EXPECT_THAT(Contents(), ElementsAreArray(expected));
}

TEST_F(BitstreamWriterTest, BackpatchSpansFlushedAndPartialWords) {
  IREE_ASSERT_OK(loom_metal_bitstream_emit_fixed(&writer_, 0, 4));
  const uint64_t patch_position =
      loom_metal_bitstream_writer_bit_position(&writer_);
  IREE_ASSERT_OK(loom_metal_bitstream_emit_fixed(&writer_, 0, 32));
  IREE_ASSERT_OK(loom_metal_bitstream_emit_fixed(&writer_, 0, 4));
  loom_metal_bitstream_backpatch_u32(&writer_, patch_position, 0xDEADBEEFu);
  IREE_ASSERT_OK(loom_metal_bitstream_align_to_word(&writer_));
  const uint8_t expected[] = {0xF0, 0xEE, 0xDB, 0xEA, 0x0D, 0x00, 0x00, 0x00};
  EXPECT_THAT(Contents(), ElementsAreArray(expected));
}

TEST_F(BitstreamWriterTest, NestedBlocksBackpatchWordLengths) {
  IREE_ASSERT_OK(loom_metal_bitstream_enter_subblock(&writer_, 8, 3));
  const uint64_t values[] = {2};
  IREE_ASSERT_OK(loom_metal_bitstream_emit_record(&writer_, 1, values, 1));
  IREE_ASSERT_OK(loom_metal_bitstream_enter_subblock(&writer_, 9, 4));
  IREE_ASSERT_OK(loom_metal_bitstream_exit_block(&writer_));
  IREE_ASSERT_OK(loom_metal_bitstream_exit_block(&writer_));
  EXPECT_EQ(loom_metal_bitstream_writer_bit_position(&writer_), 7u * 32u);
  const uint8_t expected[] = {
      0x21, 0x0C, 0x00, 0x00,  // ENTER_SUBBLOCK block 8, width 3, align
      0x05, 0x00, 0x00, 0x00,  // outer length: the five words below
      0x0B, 0x02, 0x21, 0x09,  // UNABBREV [1, 1, 2]; ENTER block 9...
      0x04, 0x00, 0x00, 0x00,  // ...width 4, align
      0x01, 0x00, 0x00, 0x00,  // inner length
      0x00, 0x00, 0x00, 0x00,  // inner END_BLOCK
      0x00, 0x00, 0x00, 0x00,  // outer END_BLOCK
  };
  EXPECT_THAT(Contents(), ElementsAreArray(expected));
}

TEST_F(BitstreamWriterTest, AbbreviatedRecordsEncodeArrayChar6AndBlob) {
  IREE_ASSERT_OK(loom_metal_bitstream_enter_subblock(&writer_, 14, 4));
  const loom_metal_bitstream_abbrev_op_t entry_ops[] = {
      loom_metal_bitstream_abbrev_op_literal(1),
      loom_metal_bitstream_abbrev_op_vbr(8),
      loom_metal_bitstream_abbrev_op_array(),
      loom_metal_bitstream_abbrev_op_char6(),
  };
  uint32_t entry_abbrev = 0;
  IREE_ASSERT_OK(loom_metal_bitstream_define_abbrev(
      &writer_, entry_ops, IREE_ARRAYSIZE(entry_ops), &entry_abbrev));
  EXPECT_EQ(entry_abbrev, 4u);
  const loom_metal_bitstream_abbrev_op_t blob_ops[] = {
      loom_metal_bitstream_abbrev_op_literal(2),
      loom_metal_bitstream_abbrev_op_blob(),
  };
  uint32_t blob_abbrev = 0;
  IREE_ASSERT_OK(loom_metal_bitstream_define_abbrev(
      &writer_, blob_ops, IREE_ARRAYSIZE(blob_ops), &blob_abbrev));
  EXPECT_EQ(blob_abbrev, 5u);

  const uint64_t entry_values[] = {7, 'a', 'B', '_'};
  IREE_ASSERT_OK(loom_metal_bitstream_emit_abbrev_record(
      &writer_, entry_abbrev, 1, entry_values, IREE_ARRAYSIZE(entry_values),
      iree_const_byte_span_empty()));
  const uint8_t blob[] = {'h', 'e', 'l', 'l', 'o'};
  IREE_ASSERT_OK(loom_metal_bitstream_emit_abbrev_record(
      &writer_, blob_abbrev, 2, nullptr, 0,
      iree_make_const_byte_span(blob, sizeof(blob))));
  IREE_ASSERT_OK(loom_metal_bitstream_exit_block(&writer_));

  const uint8_t expected[] = {
      0x39, 0x10, 0x00, 0x00,  // ENTER_SUBBLOCK block 14, width 4
      0x07, 0x00, 0x00, 0x00,  // length
      0x42, 0x06, 0x10, 0x32,  // DEFINE_ABBREV [lit 1, vbr 8, array, ...
      0x14, 0x51, 0x40, 0xE9,  // char6]; [lit 2, blob]; id 4, VBR8 7...
      0x60, 0x00, 0xB6, 0xBF,  // array of 3: 'a' 'B' '_'; id 5...
      0x0A, 0x00, 0x00, 0x00,  // blob length 5, align
      0x68, 0x65, 0x6C, 0x6C,  // "hell"
      0x6F, 0x00, 0x00, 0x00,  // "o", align
      0x00, 0x00, 0x00, 0x00,  // END_BLOCK
  };
  EXPECT_THAT(Contents(), ElementsAreArray(expected));
}

TEST_F(BitstreamWriterTest, BlockInfoAbbrevAppliesToLaterBlock) {
  IREE_ASSERT_OK(loom_metal_bitstream_enter_subblock(
      &writer_, LOOM_METAL_BITSTREAM_BLOCKINFO_BLOCK_ID, 2));
  const loom_metal_bitstream_abbrev_op_t blockinfo_ops[] = {
      loom_metal_bitstream_abbrev_op_literal(4),
      loom_metal_bitstream_abbrev_op_fixed(8),
  };
  uint32_t blockinfo_abbrev = 0;
  IREE_ASSERT_OK(loom_metal_bitstream_define_blockinfo_abbrev(
      &writer_, 17, blockinfo_ops, IREE_ARRAYSIZE(blockinfo_ops),
      &blockinfo_abbrev));
  EXPECT_EQ(blockinfo_abbrev, 4u);
  IREE_ASSERT_OK(loom_metal_bitstream_exit_block(&writer_));

  IREE_ASSERT_OK(loom_metal_bitstream_enter_subblock(&writer_, 17, 3));
  const uint64_t fixed_value[] = {0xAB};
  IREE_ASSERT_OK(loom_metal_bitstream_emit_abbrev_record(
      &writer_, blockinfo_abbrev, 4, fixed_value, 1,
      iree_const_byte_span_empty()));
  const loom_metal_bitstream_abbrev_op_t local_ops[] = {
      loom_metal_bitstream_abbrev_op_literal(5),
      loom_metal_bitstream_abbrev_op_vbr(6),
  };
  uint32_t local_abbrev = 0;
  IREE_ASSERT_OK(loom_metal_bitstream_define_abbrev(
      &writer_, local_ops, IREE_ARRAYSIZE(local_ops), &local_abbrev));
  EXPECT_EQ(local_abbrev, 5u);
  const uint64_t vbr_value[] = {40};
  IREE_ASSERT_OK(loom_metal_bitstream_emit_abbrev_record(
      &writer_, local_abbrev, 5, vbr_value, 1, iree_const_byte_span_empty()));
  IREE_ASSERT_OK(loom_metal_bitstream_exit_block(&writer_));

  const uint8_t expected[] = {
      0x01, 0x08, 0x00, 0x00,  // ENTER_SUBBLOCK BLOCKINFO, width 2
      0x02, 0x00, 0x00, 0x00,  // length
      0x07, 0x41, 0xA4, 0x48,  // SETBID 17; DEFINE_ABBREV [lit 4, ...
      0x20, 0x08, 0x00, 0x00,  // fixed 8]; END_BLOCK, align
      0x45, 0x0C, 0x00, 0x00,  // ENTER_SUBBLOCK block 17, width 3
      0x02, 0x00, 0x00, 0x00,  // length
      0x5C, 0x95, 0x58, 0x40,  // id 4 fixed 0xAB; DEFINE_ABBREV [lit 5, ...
      0xA6, 0x68, 0x00, 0x00,  // vbr 6]; id 5 VBR6 40; END_BLOCK, align
  };
  EXPECT_THAT(Contents(), ElementsAreArray(expected));
}

TEST_F(BitstreamWriterTest, LocalAbbrevsEndWithTheirBlock) {
  const loom_metal_bitstream_abbrev_op_t ops[] = {
      loom_metal_bitstream_abbrev_op_fixed(4),
  };
  uint32_t abbrev_id = 0;
  IREE_ASSERT_OK(loom_metal_bitstream_enter_subblock(&writer_, 8, 3));
  IREE_ASSERT_OK(loom_metal_bitstream_define_abbrev(
      &writer_, ops, IREE_ARRAYSIZE(ops), &abbrev_id));
  EXPECT_EQ(abbrev_id, 4u);
  IREE_ASSERT_OK(loom_metal_bitstream_enter_subblock(&writer_, 9, 3));
  IREE_ASSERT_OK(loom_metal_bitstream_define_abbrev(
      &writer_, ops, IREE_ARRAYSIZE(ops), &abbrev_id));
  EXPECT_EQ(abbrev_id, 4u);
  IREE_ASSERT_OK(loom_metal_bitstream_define_abbrev(
      &writer_, ops, IREE_ARRAYSIZE(ops), &abbrev_id));
  EXPECT_EQ(abbrev_id, 5u);
  IREE_ASSERT_OK(loom_metal_bitstream_exit_block(&writer_));
  IREE_ASSERT_OK(loom_metal_bitstream_define_abbrev(
      &writer_, ops, IREE_ARRAYSIZE(ops), &abbrev_id));
  EXPECT_EQ(abbrev_id, 5u);
  IREE_ASSERT_OK(loom_metal_bitstream_exit_block(&writer_));
}

TEST_F(BitstreamWriterTest, WrapperHeaderFramesPaddedStream) {
  IREE_ASSERT_OK(
      loom_metal_bitstream_emit_wrapper_header_placeholder(&writer_));
  IREE_ASSERT_OK(loom_metal_bitstream_emit_magic(&writer_));
  IREE_ASSERT_OK(loom_metal_bitstream_enter_subblock(&writer_, 13, 5));
  IREE_ASSERT_OK(loom_metal_bitstream_exit_block(&writer_));
  IREE_ASSERT_OK(loom_metal_bitstream_finalize_wrapper(&writer_, 0xFFFFFFFFu));
  const uint8_t expected[] = {
      0xDE, 0xC0, 0x17, 0x0B,  // wrapper magic
      0x00, 0x00, 0x00, 0x00,  // version
      0x14, 0x00, 0x00, 0x00,  // offset
      0x10, 0x00, 0x00, 0x00,  // size
      0xFF, 0xFF, 0xFF, 0xFF,  // cputype
      0x42, 0x43, 0xC0, 0xDE,  // 'BC' 0xC0DE
      0x35, 0x14, 0x00, 0x00,  // ENTER_SUBBLOCK block 13, width 5
      0x01, 0x00, 0x00, 0x00,  // length
      0x00, 0x00, 0x00, 0x00,  // END_BLOCK
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // padding to 16 bytes
  };
  EXPECT_THAT(Contents(), ElementsAreArray(expected));
}

TEST_F(BitstreamWriterTest, ReleasedContentsOutliveWriter) {
  IREE_ASSERT_OK(loom_metal_bitstream_emit_magic(&writer_));
  iree_byte_span_t contents = iree_byte_span_empty();
  loom_metal_bitstream_writer_release_contents(&writer_, &contents);
  EXPECT_EQ(loom_metal_bitstream_writer_bit_position(&writer_), 0u);
  ASSERT_EQ(contents.data_length, 4u);
  EXPECT_EQ(contents.data[0], 0x42);
  EXPECT_EQ(contents.data[3], 0xDE);
  iree_allocator_free(iree_allocator_system(), contents.data);

  IREE_ASSERT_OK(loom_metal_bitstream_emit_magic(&writer_));
  const uint8_t expected[] = {0x42, 0x43, 0xC0, 0xDE};
  EXPECT_THAT(Contents(), ElementsAreArray(expected));
}

}  // namespace
}  // namespace loom
