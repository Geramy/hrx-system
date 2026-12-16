// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/metal/air_module.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace loom {
namespace {

class AirModuleTest : public ::testing::Test {
 protected:
  AirModuleTest() {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    loom_metal_air_module_initialize(&block_pool_, &module_);
  }
  ~AirModuleTest() override {
    loom_metal_air_module_deinitialize(&module_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  loom_metal_air_type_t Int(uint32_t width) {
    loom_metal_air_type_t type = LOOM_METAL_AIR_NONE;
    IREE_CHECK_OK(loom_metal_air_type_integer(&module_, width, &type));
    return type;
  }
  loom_metal_air_type_t Get(loom_metal_air_type_kind_t kind) {
    loom_metal_air_type_t type = LOOM_METAL_AIR_NONE;
    IREE_CHECK_OK(loom_metal_air_type_get(&module_, kind, &type));
    return type;
  }
  loom_metal_air_type_t Vector(loom_metal_air_type_t element, uint32_t count) {
    loom_metal_air_type_t type = LOOM_METAL_AIR_NONE;
    IREE_CHECK_OK(loom_metal_air_type_vector(&module_, element, count, &type));
    return type;
  }
  loom_metal_air_type_t Pointer(loom_metal_air_type_t pointee, uint32_t as) {
    loom_metal_air_type_t type = LOOM_METAL_AIR_NONE;
    IREE_CHECK_OK(loom_metal_air_type_pointer(&module_, pointee, as, &type));
    return type;
  }
  loom_metal_air_value_t ConstInt(loom_metal_air_type_t type, uint64_t value) {
    loom_metal_air_value_t constant = LOOM_METAL_AIR_NONE;
    IREE_CHECK_OK(loom_metal_air_const_int(&module_, type, value, &constant));
    return constant;
  }

  std::vector<uint8_t> Serialize() {
    iree_byte_span_t contents = iree_make_byte_span(NULL, 0);
    IREE_CHECK_OK(loom_metal_air_module_serialize(
        &module_, iree_allocator_system(), &contents));
    std::vector<uint8_t> bytes(contents.data,
                               contents.data + contents.data_length);
    iree_allocator_free(iree_allocator_system(), contents.data);
    return bytes;
  }

  iree_arena_block_pool_t block_pool_;
  loom_metal_air_module_t module_;
};

static uint32_t ReadU32(const std::vector<uint8_t>& bytes, size_t offset) {
  return (uint32_t)bytes[offset] | ((uint32_t)bytes[offset + 1] << 8) |
         ((uint32_t)bytes[offset + 2] << 16) |
         ((uint32_t)bytes[offset + 3] << 24);
}

TEST_F(AirModuleTest, TypesAreInterned) {
  loom_metal_air_type_t i32 = Int(32);
  EXPECT_EQ(i32, Int(32));
  EXPECT_NE(i32, Int(64));
  EXPECT_NE(i32, LOOM_METAL_AIR_NONE);
  loom_metal_air_type_t f32 = Get(LOOM_METAL_AIR_TYPE_FLOAT);
  EXPECT_EQ(f32, Get(LOOM_METAL_AIR_TYPE_FLOAT));
  EXPECT_NE(f32, Get(LOOM_METAL_AIR_TYPE_HALF));
  EXPECT_EQ(Vector(f32, 4), Vector(f32, 4));
  EXPECT_NE(Vector(f32, 4), Vector(f32, 2));
  EXPECT_EQ(Pointer(f32, 1), Pointer(f32, 1));
  EXPECT_NE(Pointer(f32, 1), Pointer(f32, 3));
  EXPECT_EQ(loom_metal_air_type_kind(&module_, Pointer(f32, 3)),
            LOOM_METAL_AIR_TYPE_POINTER);
  EXPECT_EQ(loom_metal_air_type_count(&module_, Pointer(f32, 3)), 3u);
  EXPECT_EQ(loom_metal_air_type_element(&module_, Pointer(f32, 3)), f32);

  loom_metal_air_type_t void_type = Get(LOOM_METAL_AIR_TYPE_VOID);
  const loom_metal_air_type_t params_a[] = {i32, i32};
  const loom_metal_air_type_t params_b[] = {i32, f32};
  loom_metal_air_type_t fn_a = 0, fn_a2 = 0, fn_b = 0, fn_empty = 0;
  IREE_ASSERT_OK(
      loom_metal_air_type_function(&module_, void_type, params_a, 2, &fn_a));
  IREE_ASSERT_OK(
      loom_metal_air_type_function(&module_, void_type, params_a, 2, &fn_a2));
  IREE_ASSERT_OK(
      loom_metal_air_type_function(&module_, void_type, params_b, 2, &fn_b));
  IREE_ASSERT_OK(
      loom_metal_air_type_function(&module_, void_type, NULL, 0, &fn_empty));
  EXPECT_EQ(fn_a, fn_a2);
  EXPECT_NE(fn_a, fn_b);
  EXPECT_NE(fn_a, fn_empty);
  EXPECT_EQ(loom_metal_air_type_count(&module_, fn_a), 2u);
  EXPECT_EQ(loom_metal_air_type_element(&module_, fn_a), void_type);
}

TEST_F(AirModuleTest, ConstantsAreInterned) {
  loom_metal_air_type_t i8 = Int(8);
  loom_metal_air_type_t i32 = Int(32);
  EXPECT_EQ(ConstInt(i32, 7), ConstInt(i32, 7));
  EXPECT_NE(ConstInt(i32, 7), ConstInt(i32, 8));
  EXPECT_NE(ConstInt(i32, 7), ConstInt(i8, 7));
  // Values are truncated to the type width before interning.
  EXPECT_EQ(ConstInt(i8, 0x1FF), ConstInt(i8, 0xFF));
  EXPECT_EQ(loom_metal_air_value_type(&module_, ConstInt(i8, 1)), i8);

  loom_metal_air_value_t one = 0, one_again = 0, half_one = 0;
  IREE_ASSERT_OK(loom_metal_air_const_f32(&module_, 1.0f, &one));
  IREE_ASSERT_OK(loom_metal_air_const_float_bits(
      &module_, Get(LOOM_METAL_AIR_TYPE_FLOAT), 0x3F800000u, &one_again));
  IREE_ASSERT_OK(loom_metal_air_const_float_bits(
      &module_, Get(LOOM_METAL_AIR_TYPE_HALF), 0x3C00u, &half_one));
  EXPECT_EQ(one, one_again);
  EXPECT_NE(one, half_one);

  loom_metal_air_value_t undef = 0, poison = 0, null = 0, undef2 = 0;
  IREE_ASSERT_OK(loom_metal_air_const_undef(&module_, i32, &undef));
  IREE_ASSERT_OK(loom_metal_air_const_poison(&module_, i32, &poison));
  IREE_ASSERT_OK(loom_metal_air_const_null(&module_, i32, &null));
  IREE_ASSERT_OK(loom_metal_air_const_undef(&module_, i32, &undef2));
  EXPECT_EQ(undef, undef2);
  EXPECT_NE(undef, poison);
  EXPECT_NE(undef, null);

  loom_metal_air_type_t v4 = Vector(i32, 4);
  const loom_metal_air_value_t lanes[] = {ConstInt(i32, 3), ConstInt(i32, 3),
                                          ConstInt(i32, 3), ConstInt(i32, 3)};
  loom_metal_air_value_t aggregate = 0, splat = 0, other = 0;
  IREE_ASSERT_OK(
      loom_metal_air_const_aggregate(&module_, v4, lanes, 4, &aggregate));
  IREE_ASSERT_OK(
      loom_metal_air_const_splat(&module_, v4, ConstInt(i32, 3), &splat));
  IREE_ASSERT_OK(
      loom_metal_air_const_splat(&module_, v4, ConstInt(i32, 4), &other));
  EXPECT_EQ(aggregate, splat);
  EXPECT_NE(aggregate, other);
  EXPECT_EQ(loom_metal_air_value_type(&module_, splat), v4);
}

TEST_F(AirModuleTest, AttributesAndMetadataAreInterned) {
  const loom_metal_air_attribute_t attributes[] = {
      loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_NO_UNWIND),
      loom_metal_air_attribute_string("max-work-group-size", "1024"),
  };
  loom_metal_air_attribute_set_t set = 0, set_again = 0, empty = 1;
  IREE_ASSERT_OK(loom_metal_air_attribute_set(&module_, attributes, 2, &set));
  IREE_ASSERT_OK(
      loom_metal_air_attribute_set(&module_, attributes, 2, &set_again));
  IREE_ASSERT_OK(loom_metal_air_attribute_set(&module_, NULL, 0, &empty));
  EXPECT_EQ(set, set_again);
  EXPECT_EQ(empty, LOOM_METAL_AIR_NONE);

  const loom_metal_air_attribute_set_t params[] = {set, LOOM_METAL_AIR_NONE};
  loom_metal_air_attribute_list_t list = 0, trimmed = 0, none = 1;
  IREE_ASSERT_OK(loom_metal_air_attribute_list(
      &module_, set, LOOM_METAL_AIR_NONE, params, 2, &list));
  IREE_ASSERT_OK(loom_metal_air_attribute_list(
      &module_, set, LOOM_METAL_AIR_NONE, params, 1, &trimmed));
  IREE_ASSERT_OK(loom_metal_air_attribute_list(
      &module_, LOOM_METAL_AIR_NONE, LOOM_METAL_AIR_NONE, NULL, 0, &none));
  EXPECT_EQ(list, trimmed);
  EXPECT_EQ(none, LOOM_METAL_AIR_NONE);

  loom_metal_air_metadata_t a = 0, a2 = 0, b = 0, i = 0, node = 0, node2 = 0;
  IREE_ASSERT_OK(
      loom_metal_air_md_string(&module_, iree_make_cstring_view("a"), &a));
  IREE_ASSERT_OK(
      loom_metal_air_md_string(&module_, iree_make_cstring_view("a"), &a2));
  IREE_ASSERT_OK(
      loom_metal_air_md_string(&module_, iree_make_cstring_view("b"), &b));
  IREE_ASSERT_OK(loom_metal_air_md_i32(&module_, 5, &i));
  EXPECT_EQ(a, a2);
  EXPECT_NE(a, b);
  const loom_metal_air_metadata_t operands[] = {a, i, LOOM_METAL_AIR_NONE};
  IREE_ASSERT_OK(loom_metal_air_md_node(&module_, operands, 3, &node));
  IREE_ASSERT_OK(loom_metal_air_md_node(&module_, operands, 3, &node2));
  EXPECT_EQ(node, node2);
}

TEST_F(AirModuleTest, DeclarationsAreDedupedByName) {
  loom_metal_air_type_t i32 = Int(32);
  const loom_metal_air_type_t params[] = {i32, i32};
  loom_metal_air_type_t fn_type = 0;
  IREE_ASSERT_OK(loom_metal_air_type_function(
      &module_, Get(LOOM_METAL_AIR_TYPE_VOID), params, 2, &fn_type));
  loom_metal_air_value_t a = 0, b = 0, c = 0;
  IREE_ASSERT_OK(loom_metal_air_module_get_or_declare_function(
      &module_, iree_make_cstring_view("air.wg.barrier"), fn_type,
      LOOM_METAL_AIR_NONE, &a));
  IREE_ASSERT_OK(loom_metal_air_module_get_or_declare_function(
      &module_, iree_make_cstring_view("air.wg.barrier"), fn_type,
      LOOM_METAL_AIR_NONE, &b));
  IREE_ASSERT_OK(loom_metal_air_module_get_or_declare_function(
      &module_, iree_make_cstring_view("air.simdgroup.barrier"), fn_type,
      LOOM_METAL_AIR_NONE, &c));
  EXPECT_EQ(a, b);
  EXPECT_NE(a, c);
  EXPECT_EQ(loom_metal_air_value_type(&module_, a), Pointer(fn_type, 0));
}

TEST_F(AirModuleTest, InstructionResultTypesAreDerived) {
  loom_metal_air_type_t i32 = Int(32);
  loom_metal_air_type_t i64 = Int(64);
  loom_metal_air_type_t f32 = Get(LOOM_METAL_AIR_TYPE_FLOAT);
  loom_metal_air_type_t v4f = Vector(f32, 4);
  loom_metal_air_type_t array = 0;
  IREE_ASSERT_OK(loom_metal_air_type_array(&module_, f32, 64, &array));
  loom_metal_air_type_t device_v4f = Pointer(v4f, 1);
  const loom_metal_air_type_t params[] = {device_v4f, i32};
  loom_metal_air_type_t fn_type = 0;
  IREE_ASSERT_OK(loom_metal_air_type_function(
      &module_, Get(LOOM_METAL_AIR_TYPE_VOID), params, 2, &fn_type));
  loom_metal_air_value_t fn = 0;
  IREE_ASSERT_OK(loom_metal_air_module_define_function(
      &module_, iree_make_cstring_view("k"), fn_type, LOOM_METAL_AIR_NONE,
      &fn));
  loom_metal_air_block_t entry = 0;
  IREE_ASSERT_OK(loom_metal_air_function_append_block(&module_, fn, &entry));
  loom_metal_air_value_t p0 = loom_metal_air_function_parameter(&module_, fn, 0);
  loom_metal_air_value_t p1 = loom_metal_air_function_parameter(&module_, fn, 1);
  EXPECT_EQ(loom_metal_air_value_type(&module_, p0), device_v4f);
  EXPECT_EQ(loom_metal_air_value_type(&module_, p1), i32);

  loom_metal_air_value_t index = 0, gep = 0, load = 0, cmp = 0, lane = 0;
  IREE_ASSERT_OK(loom_metal_air_build_cast(
      &module_, entry, LOOM_METAL_AIR_CAST_ZEXT, p1, i64, &index));
  IREE_ASSERT_OK(
      loom_metal_air_build_gep(&module_, entry, true, p0, &index, 1, &gep));
  EXPECT_EQ(loom_metal_air_value_type(&module_, gep), device_v4f);
  IREE_ASSERT_OK(loom_metal_air_build_load(&module_, entry, gep, 16, &load));
  EXPECT_EQ(loom_metal_air_value_type(&module_, load), v4f);
  IREE_ASSERT_OK(loom_metal_air_build_cmp(&module_, entry,
                                          LOOM_METAL_AIR_FCMP_OGT, 0, load,
                                          load, &cmp));
  EXPECT_EQ(loom_metal_air_value_type(&module_, cmp), Vector(Int(1), 4));
  IREE_ASSERT_OK(loom_metal_air_build_extract_element(
      &module_, entry, load, ConstInt(i32, 2), &lane));
  EXPECT_EQ(loom_metal_air_value_type(&module_, lane), f32);
  const int32_t mask[] = {1, 0, -1};
  loom_metal_air_value_t shuffled = 0;
  IREE_ASSERT_OK(loom_metal_air_build_shuffle_vector(&module_, entry, load,
                                                     load, mask, 3, &shuffled));
  EXPECT_EQ(loom_metal_air_value_type(&module_, shuffled), Vector(f32, 3));

  loom_metal_air_global_options_t options = {};
  options.name = iree_make_cstring_view("tg");
  options.value_type = array;
  options.address_space = LOOM_METAL_AIR_ADDRESS_SPACE_THREADGROUP;
  IREE_ASSERT_OK(loom_metal_air_const_undef(&module_, array,
                                            &options.initializer));
  options.alignment = 4;
  options.linkage = LOOM_METAL_AIR_LINKAGE_INTERNAL;
  loom_metal_air_value_t global = 0;
  IREE_ASSERT_OK(loom_metal_air_module_add_global(&module_, &options, &global));
  EXPECT_EQ(loom_metal_air_value_type(&module_, global), Pointer(array, 3));
  const loom_metal_air_value_t indices[] = {ConstInt(i64, 0), index};
  loom_metal_air_value_t element = 0;
  IREE_ASSERT_OK(loom_metal_air_build_gep(&module_, entry, true, global,
                                          indices, 2, &element));
  EXPECT_EQ(loom_metal_air_value_type(&module_, element), Pointer(f32, 3));
  IREE_ASSERT_OK(loom_metal_air_build_store(&module_, entry, lane, element, 4));
  loom_metal_air_value_t local = 0;
  IREE_ASSERT_OK(
      loom_metal_air_build_alloca(&module_, entry, array, 16, &local));
  EXPECT_EQ(loom_metal_air_value_type(&module_, local), Pointer(array, 0));
  const loom_metal_air_value_t local_indices[] = {ConstInt(i64, 0), index};
  loom_metal_air_value_t local_element = 0;
  IREE_ASSERT_OK(loom_metal_air_build_gep(&module_, entry, true, local,
                                          local_indices, 2, &local_element));
  EXPECT_EQ(loom_metal_air_value_type(&module_, local_element),
            Pointer(f32, 0));
  IREE_ASSERT_OK(
      loom_metal_air_build_store(&module_, entry, lane, local_element, 4));
  IREE_ASSERT_OK(
      loom_metal_air_build_ret(&module_, entry, LOOM_METAL_AIR_NONE));

  std::vector<uint8_t> bytes = Serialize();
  ASSERT_GE(bytes.size(), 24u);
  EXPECT_EQ(ReadU32(bytes, 0), 0x0B17C0DEu);
}

// Builds a counted loop whose header phis take their latch values from
// instructions created later. |phis_last| creates the phis after the header's
// other instructions to exercise phi placement.
static void BuildLoop(loom_metal_air_module_t* module, bool phis_last) {
  loom_metal_air_type_t i32 = 0, void_type = 0, fn_type = 0;
  IREE_CHECK_OK(loom_metal_air_type_integer(module, 32, &i32));
  IREE_CHECK_OK(
      loom_metal_air_type_get(module, LOOM_METAL_AIR_TYPE_VOID, &void_type));
  IREE_CHECK_OK(
      loom_metal_air_type_function(module, i32, &i32, 1, &fn_type));
  loom_metal_air_value_t fn = 0;
  IREE_CHECK_OK(loom_metal_air_module_define_function(
      module, iree_make_cstring_view("sum"), fn_type, LOOM_METAL_AIR_NONE,
      &fn));
  loom_metal_air_block_t entry = 0, header = 0, exit_block = 0;
  IREE_CHECK_OK(loom_metal_air_function_append_block(module, fn, &entry));
  IREE_CHECK_OK(loom_metal_air_function_append_block(module, fn, &header));
  IREE_CHECK_OK(loom_metal_air_function_append_block(module, fn, &exit_block));
  loom_metal_air_value_t zero = 0, one = 0;
  IREE_CHECK_OK(loom_metal_air_const_int(module, i32, 0, &zero));
  IREE_CHECK_OK(loom_metal_air_const_int(module, i32, 1, &one));
  loom_metal_air_value_t n = loom_metal_air_function_parameter(module, fn, 0);
  IREE_CHECK_OK(loom_metal_air_build_br(module, entry, header));

  loom_metal_air_value_t iv = 0, acc = 0;
  if (!phis_last) {
    IREE_CHECK_OK(loom_metal_air_build_phi(module, header, i32, &iv));
    IREE_CHECK_OK(loom_metal_air_build_phi(module, header, i32, &acc));
  }
  // An instruction that does not use the phis; with |phis_last| it is built
  // before them yet must still serialize after them.
  loom_metal_air_value_t n_plus_one = 0;
  IREE_CHECK_OK(loom_metal_air_build_binop(module, header,
                                           LOOM_METAL_AIR_BINOP_ADD, 0, n, one,
                                           &n_plus_one));
  if (phis_last) {
    IREE_CHECK_OK(loom_metal_air_build_phi(module, header, i32, &iv));
    IREE_CHECK_OK(loom_metal_air_build_phi(module, header, i32, &acc));
  }
  loom_metal_air_value_t next_iv = 0, next_acc = 0, done = 0;
  IREE_CHECK_OK(loom_metal_air_build_binop(module, header,
                                           LOOM_METAL_AIR_BINOP_ADD,
                                           LOOM_METAL_AIR_BINOP_FLAG_NUW, iv,
                                           one, &next_iv));
  IREE_CHECK_OK(loom_metal_air_build_binop(module, header,
                                           LOOM_METAL_AIR_BINOP_ADD, 0, acc, iv,
                                           &next_acc));
  IREE_CHECK_OK(loom_metal_air_build_cmp(module, header,
                                         LOOM_METAL_AIR_ICMP_EQ, 0, next_iv,
                                         n_plus_one, &done));
  IREE_CHECK_OK(
      loom_metal_air_build_cond_br(module, header, done, exit_block, header));
  IREE_CHECK_OK(loom_metal_air_phi_add_incoming(module, iv, zero, entry));
  IREE_CHECK_OK(loom_metal_air_phi_add_incoming(module, iv, next_iv, header));
  IREE_CHECK_OK(loom_metal_air_phi_add_incoming(module, acc, zero, entry));
  IREE_CHECK_OK(
      loom_metal_air_phi_add_incoming(module, acc, next_acc, header));
  IREE_CHECK_OK(loom_metal_air_build_ret(module, exit_block, next_acc));
}

static std::vector<uint8_t> SerializeLoop(bool phis_last) {
  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &block_pool);
  loom_metal_air_module_t module;
  loom_metal_air_module_initialize(&block_pool, &module);
  BuildLoop(&module, phis_last);
  iree_byte_span_t contents = iree_make_byte_span(NULL, 0);
  IREE_CHECK_OK(loom_metal_air_module_serialize(
      &module, iree_allocator_system(), &contents));
  std::vector<uint8_t> bytes(contents.data,
                             contents.data + contents.data_length);
  iree_allocator_free(iree_allocator_system(), contents.data);
  loom_metal_air_module_deinitialize(&module);
  iree_arena_block_pool_deinitialize(&block_pool);
  return bytes;
}

// Builds a loop that reads through typed views of a parameter, an instruction
// in the entry block, and a header phi. With |late_casts| the entry block is
// finished first and every view is placed afterwards by
// build_cast_after_definition; otherwise each view is built in program order.
static void BuildTypedViews(loom_metal_air_module_t* module, bool late_casts) {
  loom_metal_air_type_t i8 = 0, i32 = 0, i1 = 0, void_type = 0, fn_type = 0;
  IREE_CHECK_OK(loom_metal_air_type_integer(module, 8, &i8));
  IREE_CHECK_OK(loom_metal_air_type_integer(module, 32, &i32));
  IREE_CHECK_OK(loom_metal_air_type_integer(module, 1, &i1));
  IREE_CHECK_OK(
      loom_metal_air_type_get(module, LOOM_METAL_AIR_TYPE_VOID, &void_type));
  loom_metal_air_type_t bytes = 0, words = 0;
  IREE_CHECK_OK(loom_metal_air_type_pointer(module, i8, 3, &bytes));
  IREE_CHECK_OK(loom_metal_air_type_pointer(module, i32, 3, &words));
  const loom_metal_air_type_t params[2] = {bytes, i32};
  IREE_CHECK_OK(
      loom_metal_air_type_function(module, void_type, params, 2, &fn_type));
  loom_metal_air_value_t fn = 0;
  IREE_CHECK_OK(loom_metal_air_module_define_function(
      module, iree_make_cstring_view("views"), fn_type, LOOM_METAL_AIR_NONE,
      &fn));
  loom_metal_air_block_t entry = 0, header = 0, exit_block = 0;
  IREE_CHECK_OK(loom_metal_air_function_append_block(module, fn, &entry));
  IREE_CHECK_OK(loom_metal_air_function_append_block(module, fn, &header));
  IREE_CHECK_OK(loom_metal_air_function_append_block(module, fn, &exit_block));
  const loom_metal_air_value_t base =
      loom_metal_air_function_parameter(module, fn, 0);
  const loom_metal_air_value_t stride =
      loom_metal_air_function_parameter(module, fn, 1);

  loom_metal_air_value_t base_view = 0, offset = 0, offset_view = 0;
  if (!late_casts) {
    IREE_CHECK_OK(loom_metal_air_build_cast(module, entry,
                                            LOOM_METAL_AIR_CAST_BITCAST, base,
                                            words, &base_view));
  }
  IREE_CHECK_OK(loom_metal_air_build_gep(module, entry, /*inbounds=*/false,
                                         base, &stride, 1, &offset));
  if (!late_casts) {
    IREE_CHECK_OK(loom_metal_air_build_cast(module, entry,
                                            LOOM_METAL_AIR_CAST_BITCAST,
                                            offset, words, &offset_view));
  }
  IREE_CHECK_OK(loom_metal_air_build_br(module, entry, header));

  loom_metal_air_value_t cursor = 0, cursor_view = 0;
  IREE_CHECK_OK(loom_metal_air_build_phi(module, header, bytes, &cursor));
  if (late_casts) {
    IREE_CHECK_OK(loom_metal_air_build_cast_after_definition(
        module, entry, LOOM_METAL_AIR_CAST_BITCAST, base, words, &base_view));
    IREE_CHECK_OK(loom_metal_air_build_cast_after_definition(
        module, entry, LOOM_METAL_AIR_CAST_BITCAST, offset, words,
        &offset_view));
    IREE_CHECK_OK(loom_metal_air_build_cast_after_definition(
        module, entry, LOOM_METAL_AIR_CAST_BITCAST, cursor, words,
        &cursor_view));
  } else {
    IREE_CHECK_OK(loom_metal_air_build_cast(module, header,
                                            LOOM_METAL_AIR_CAST_BITCAST,
                                            cursor, words, &cursor_view));
  }
  loom_metal_air_value_t a = 0, b = 0, c = 0, next = 0, done = 0;
  IREE_CHECK_OK(loom_metal_air_build_load(module, header, base_view, 4, &a));
  IREE_CHECK_OK(loom_metal_air_build_load(module, header, offset_view, 4, &b));
  IREE_CHECK_OK(loom_metal_air_build_load(module, header, cursor_view, 4, &c));
  IREE_CHECK_OK(loom_metal_air_build_gep(module, header, /*inbounds=*/false,
                                         cursor, &a, 1, &next));
  IREE_CHECK_OK(loom_metal_air_build_cmp(module, header, LOOM_METAL_AIR_ICMP_EQ,
                                         0, b, c, &done));
  IREE_CHECK_OK(
      loom_metal_air_build_cond_br(module, header, done, exit_block, header));
  IREE_CHECK_OK(loom_metal_air_phi_add_incoming(module, cursor, offset, entry));
  IREE_CHECK_OK(loom_metal_air_phi_add_incoming(module, cursor, next, header));
  IREE_CHECK_OK(
      loom_metal_air_build_ret(module, exit_block, LOOM_METAL_AIR_NONE));
}

static std::vector<uint8_t> SerializeTypedViews(bool late_casts) {
  iree_arena_block_pool_t block_pool;
  iree_arena_block_pool_initialize(4096, iree_allocator_system(), &block_pool);
  loom_metal_air_module_t module;
  loom_metal_air_module_initialize(&block_pool, &module);
  BuildTypedViews(&module, late_casts);
  iree_byte_span_t contents = iree_make_byte_span(NULL, 0);
  IREE_CHECK_OK(loom_metal_air_module_serialize(
      &module, iree_allocator_system(), &contents));
  std::vector<uint8_t> bytes(contents.data,
                             contents.data + contents.data_length);
  iree_allocator_free(iree_allocator_system(), contents.data);
  loom_metal_air_module_deinitialize(&module);
  iree_arena_block_pool_deinitialize(&block_pool);
  return bytes;
}

TEST(AirModuleLoopTest, CastsAfterDefinitionMatchProgramOrder) {
  // Casts placed after the fact land at the block start for a parameter,
  // directly after a mid-block instruction, and after the phis for a phi.
  EXPECT_EQ(SerializeTypedViews(false), SerializeTypedViews(true));
}

TEST(AirModuleLoopTest, PhisPrecedeTheirBlockRegardlessOfCreationOrder) {
  std::vector<uint8_t> phis_first = SerializeLoop(false);
  std::vector<uint8_t> phis_last = SerializeLoop(true);
  // Phi placement differs only in value-handle creation order, which must not
  // change the serialized layout: phis sit at the top of the header either
  // way, and every forward reference encodes identically.
  EXPECT_EQ(phis_first, phis_last);
}

TEST_F(AirModuleTest, StructReturnsCrossCalls) {
  const loom_metal_air_type_t i32 = Int(32);
  const loom_metal_air_type_t f32 = Get(LOOM_METAL_AIR_TYPE_FLOAT);
  const loom_metal_air_type_t members[2] = {i32, f32};
  const loom_metal_air_type_t swapped[2] = {f32, i32};
  loom_metal_air_type_t pair = 0, pair_again = 0, other = 0;
  IREE_ASSERT_OK(loom_metal_air_type_struct(&module_, members, 2, &pair));
  IREE_ASSERT_OK(loom_metal_air_type_struct(&module_, members, 2, &pair_again));
  IREE_ASSERT_OK(loom_metal_air_type_struct(&module_, swapped, 2, &other));
  EXPECT_EQ(pair, pair_again);
  EXPECT_NE(pair, other);
  EXPECT_EQ(loom_metal_air_type_kind(&module_, pair),
            LOOM_METAL_AIR_TYPE_STRUCT);
  EXPECT_EQ(loom_metal_air_type_count(&module_, pair), 2u);
  EXPECT_EQ(loom_metal_air_type_struct_member(&module_, pair, 1), f32);

  // make_pair(i32, f32) -> {i32, f32} built with insertvalue.
  loom_metal_air_type_t make_type = 0;
  IREE_ASSERT_OK(
      loom_metal_air_type_function(&module_, pair, members, 2, &make_type));
  loom_metal_air_value_t make = 0;
  IREE_ASSERT_OK(loom_metal_air_module_define_function(
      &module_, iree_make_cstring_view("make_pair"), make_type,
      LOOM_METAL_AIR_NONE, &make));
  loom_metal_air_block_t make_entry = 0;
  IREE_ASSERT_OK(
      loom_metal_air_function_append_block(&module_, make, &make_entry));
  loom_metal_air_value_t aggregate = 0;
  IREE_ASSERT_OK(loom_metal_air_const_undef(&module_, pair, &aggregate));
  for (uint32_t i = 0; i < 2; ++i) {
    IREE_ASSERT_OK(loom_metal_air_build_insert_value(
        &module_, make_entry, aggregate,
        loom_metal_air_function_parameter(&module_, make, i), i, &aggregate));
    EXPECT_EQ(loom_metal_air_value_type(&module_, aggregate), pair);
  }
  IREE_ASSERT_OK(loom_metal_air_build_ret(&module_, make_entry, aggregate));

  // second_member(i32, f32) -> f32 calls make_pair and extracts member 1.
  loom_metal_air_type_t second_type = 0;
  IREE_ASSERT_OK(
      loom_metal_air_type_function(&module_, f32, members, 2, &second_type));
  loom_metal_air_value_t second = 0;
  IREE_ASSERT_OK(loom_metal_air_module_define_function(
      &module_, iree_make_cstring_view("second_member"), second_type,
      LOOM_METAL_AIR_NONE, &second));
  loom_metal_air_block_t entry = 0;
  IREE_ASSERT_OK(
      loom_metal_air_function_append_block(&module_, second, &entry));
  const loom_metal_air_value_t args[2] = {
      loom_metal_air_function_parameter(&module_, second, 0),
      loom_metal_air_function_parameter(&module_, second, 1),
  };
  loom_metal_air_value_t returned = 0, member = 0;
  IREE_ASSERT_OK(loom_metal_air_build_call(&module_, entry, make, args, 2, NULL,
                                           &returned));
  EXPECT_EQ(loom_metal_air_value_type(&module_, returned), pair);
  IREE_ASSERT_OK(loom_metal_air_build_extract_value(&module_, entry, returned,
                                                    1, &member));
  EXPECT_EQ(loom_metal_air_value_type(&module_, member), f32);
  IREE_ASSERT_OK(loom_metal_air_build_ret(&module_, entry, member));
  EXPECT_FALSE(Serialize().empty());
}

TEST_F(AirModuleTest, SerializationIsWrappedPaddedAndRepeatable) {
  IREE_ASSERT_OK(loom_metal_air_module_add_air_metadata(&module_, NULL));
  BuildLoop(&module_, false);
  std::vector<uint8_t> first = Serialize();
  std::vector<uint8_t> second = Serialize();
  EXPECT_EQ(first, second);
  ASSERT_GE(first.size(), 32u);
  EXPECT_EQ(first.size() % 16, 0u);
  EXPECT_EQ(ReadU32(first, 0), 0x0B17C0DEu);  // wrapper magic
  EXPECT_EQ(ReadU32(first, 4), 0u);           // version
  EXPECT_EQ(ReadU32(first, 8), 20u);          // offset
  const uint32_t size = ReadU32(first, 12);
  EXPECT_EQ(ReadU32(first, 16), 0xFFFFFFFFu);  // cputype
  EXPECT_LE(20u + size, first.size());
  EXPECT_GT(20u + size + 16, first.size());
  EXPECT_EQ(size % 4, 0u);
  // 'BC' 0xC0DE magic.
  EXPECT_EQ(first[20], 'B');
  EXPECT_EQ(first[21], 'C');
  EXPECT_EQ(first[22], 0xC0);
  EXPECT_EQ(first[23], 0xDE);
  // The STRTAB blob holds the function name.
  const char name[] = "sum";
  EXPECT_NE(std::search(first.begin(), first.end(), name, name + 3),
            first.end());
}

TEST_F(AirModuleTest, OpaqueStructTypesAreInternedAndSerialized) {
  loom_metal_air_type_t inst_a = LOOM_METAL_AIR_NONE;
  loom_metal_air_type_t inst_b = LOOM_METAL_AIR_NONE;
  loom_metal_air_type_t prim = LOOM_METAL_AIR_NONE;
  IREE_ASSERT_OK(loom_metal_air_type_opaque_struct(
      &module_, IREE_SV("struct._instance_acceleration_structure_t"), &inst_a));
  IREE_ASSERT_OK(loom_metal_air_type_opaque_struct(
      &module_, IREE_SV("struct._instance_acceleration_structure_t"), &inst_b));
  IREE_ASSERT_OK(loom_metal_air_type_opaque_struct(
      &module_, IREE_SV("struct._primitive_acceleration_structure_t"), &prim));
  EXPECT_EQ(inst_a, inst_b);
  EXPECT_NE(inst_a, prim);
  EXPECT_EQ(loom_metal_air_type_kind(&module_, inst_a),
            LOOM_METAL_AIR_TYPE_OPAQUE_STRUCT);
  loom_metal_air_type_t ptr_a = Pointer(inst_a, 1);
  EXPECT_EQ(ptr_a, Pointer(inst_b, 1));
  EXPECT_NE(ptr_a, Pointer(prim, 1));
  std::vector<uint8_t> bytes = Serialize();
  EXPECT_FALSE(bytes.empty());
  EXPECT_EQ(bytes.size() % 16, 0u);
}

TEST_F(AirModuleTest, EmptyModuleSerializes) {
  std::vector<uint8_t> bytes = Serialize();
  EXPECT_EQ(bytes.size() % 16, 0u);
  EXPECT_EQ(ReadU32(bytes, 0), 0x0B17C0DEu);
}

}  // namespace
}  // namespace loom
