// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/executable_format.h"

#include <string>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

// Minimal container: the parser only checks the leading "MTLB" magic.
static const std::string kLibrary("MTLB\x01\x80\0\0rest", 12);

class MetalExecutableFormatTest : public ::testing::Test {
 protected:
  void TearDown() override {
    iree_hal_metal_executable_info_deinitialize(&info_,
                                                iree_allocator_system());
  }

  // Parses |metadata| packaged as a metallib executable: the metadata comment
  // block, a NUL separator, and the container bytes.
  iree_status_t Parse(const std::string& metadata) {
    std::string data = metadata;
    data.push_back('\0');
    data += kLibrary;
    return ParseBytes(data);
  }

  // Parses |data| exactly as given.
  iree_status_t ParseBytes(const std::string& data) {
    data_ = data;
    return iree_hal_metal_executable_info_parse(
        iree_make_const_byte_span(data_.data(), data_.size()),
        iree_allocator_system(), &info_);
  }

  std::string data_;
  iree_hal_metal_executable_info_t info_ = {};
};

TEST_F(MetalExecutableFormatTest, ParsesCopyFixture) {
  IREE_ASSERT_OK(
      Parse("// loom.metal.v1\n"
            "// iree.metal.bda.v1[copy_i32].workgroup_size=4,1,1\n"
            "// iree.metal.bda.v1[copy_i32].root=0,32\n"
            "// iree.metal.bda.v1[copy_i32].constant_offset=32\n"
            "// iree.metal.bda.v1[copy_i32].constant_length=0\n"
            "// iree.metal.bda.v1[copy_i32].bindings=2\n"
            "// iree.metal.bda.parameters.v1[copy_i32]=b0;b1\n"));
  EXPECT_EQ(info_.language_version, IREE_HAL_METAL_LANGUAGE_VERSION_3_2);
  EXPECT_EQ(info_.math_mode, IREE_HAL_METAL_MATH_MODE_RELAXED);
  ASSERT_EQ(info_.export_count, 1u);
  const iree_hal_metal_export_metadata_t& e = info_.exports[0];
  EXPECT_TRUE(iree_string_view_equal(e.name, IREE_SV("copy_i32")));
  EXPECT_EQ(e.workgroup_size[0], 4u);
  EXPECT_EQ(e.workgroup_size[1], 1u);
  EXPECT_EQ(e.workgroup_size[2], 1u);
  EXPECT_EQ(e.root_offset, 0u);
  EXPECT_EQ(e.root_length, 32u);
  EXPECT_EQ(e.constant_offset, 32u);
  EXPECT_EQ(e.constant_byte_length, 0u);
  EXPECT_TRUE(e.binding_count_known);
  EXPECT_EQ(e.binding_count, 2);
  ASSERT_EQ(e.parameter_count, 2);
  EXPECT_EQ(e.parameters[0].type,
            IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BINDING);
  EXPECT_EQ(e.parameters[1].offset, 1);
}

TEST_F(MetalExecutableFormatTest, IgnoresRecordsAfterFirstNonCommentLine) {
  IREE_ASSERT_OK(
      Parse("// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"
            "not a comment\n"
            "// iree.metal.bda.v1[ignored].workgroup_size=1,1,1\n"));
  ASSERT_EQ(info_.export_count, 1u);
  EXPECT_TRUE(iree_string_view_equal(info_.exports[0].name, IREE_SV("k")));
}

TEST_F(MetalExecutableFormatTest, ParsesMetallibCarrier) {
  std::string data =
      "// loom.metal.v1 language=4.0\n"
      "// iree.metal.bda.v1[k].workgroup_size=32,1,1\n"
      "// iree.metal.bda.v1[k].bindings=1\n";
  data.append(3, '\0');
  data += kLibrary;
  IREE_ASSERT_OK(ParseBytes(data));
  EXPECT_EQ(info_.language_version, IREE_HAL_METAL_LANGUAGE_VERSION_4_0);
  ASSERT_EQ(info_.export_count, 1u);
  EXPECT_EQ(info_.exports[0].workgroup_size[0], 32u);
  ASSERT_EQ(info_.library.data_length, kLibrary.size());
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(info_.library.data),
                        info_.library.data_length),
            kLibrary);
  EXPECT_EQ(info_.source.data[info_.source.size - 1], '\n');
}

TEST_F(MetalExecutableFormatTest, SourceWithTrailingNulsHasNoLibrary) {
  std::string data =
      "// loom.metal.v1\n"
      "// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"
      "kernel void k() {}\n";
  data.append(4, '\0');
  IREE_ASSERT_OK(ParseBytes(data));
  EXPECT_EQ(info_.library.data_length, 0u);
}

TEST_F(MetalExecutableFormatTest, HeaderOptions) {
  IREE_ASSERT_OK(
      Parse("// loom.metal.v1 language=4.0 math=safe future=thing\n"
            "// iree.metal.bda.v1[k].workgroup_size=32,2,1\n"));
  EXPECT_EQ(info_.language_version, IREE_HAL_METAL_LANGUAGE_VERSION_4_0);
  EXPECT_EQ(info_.math_mode, IREE_HAL_METAL_MATH_MODE_SAFE);
  EXPECT_FALSE(info_.exports[0].binding_count_known);
}

TEST_F(MetalExecutableFormatTest, FastMath) {
  IREE_ASSERT_OK(
      Parse("// loom.metal.v1 math=fast\n"
            "// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"));
  EXPECT_EQ(info_.math_mode, IREE_HAL_METAL_MATH_MODE_FAST);
}

TEST_F(MetalExecutableFormatTest, RejectsBadHeaderValue) {
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse("// loom.metal.v1 language=5.0\n"
            "// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"));
}

TEST_F(MetalExecutableFormatTest, RequiresWorkgroupSize) {
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse("// iree.metal.bda.v1[k].bindings=1\n"));
}

TEST_F(MetalExecutableFormatTest, RequiresExports) {
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse("// loom.metal.v1\n"));
}

TEST_F(MetalExecutableFormatTest, MultipleExportsAndBindingRequirements) {
  IREE_ASSERT_OK(
      Parse("\n"
            "// iree.metal.bda.v1[a].binding.1=16,64\n"
            "// iree.metal.bda.v1[a].bindings=2\n"
            "// iree.metal.bda.v1[a].workgroup_size=64,1,1\n"
            "// iree.metal.bda.v1[b].workgroup_size=8,8,1\n"
            "// iree.metal.bda.v1[b].constant_length=12\n"
            "// iree.metal.bda.v1[b].bindings=0\n"
            "// iree.metal.bda.parameters.v1[b]=c0,4;c4,8\n"));
  ASSERT_EQ(info_.export_count, 2u);
  EXPECT_TRUE(iree_string_view_equal(info_.exports[0].name, IREE_SV("a")));
  ASSERT_EQ(info_.exports[0].binding_requirement_count, 2u);
  EXPECT_EQ(info_.exports[0].binding_requirements[0].minimum_alignment, 1u);
  EXPECT_EQ(info_.exports[0].binding_requirements[1].minimum_alignment, 16u);
  EXPECT_EQ(info_.exports[0].binding_requirements[1].minimum_length, 64u);
  EXPECT_EQ(info_.exports[1].constant_byte_length, 12u);
  ASSERT_EQ(info_.exports[1].parameter_count, 2);
  EXPECT_EQ(info_.exports[1].parameters[1].size, 8);
}

TEST_F(MetalExecutableFormatTest, RejectsParameterMismatch) {
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse("// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"
                              "// iree.metal.bda.v1[k].bindings=2\n"
                              "// iree.metal.bda.v1[k].constant_length=0\n"
                              "// iree.metal.bda.parameters.v1[k]=b0\n"));
}

TEST_F(MetalExecutableFormatTest, RejectsDuplicateField) {
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse("// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"
            "// iree.metal.bda.v1[k].workgroup_size=2,1,1\n"));
}

TEST_F(MetalExecutableFormatTest, RejectsUnknownField) {
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse("// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"
                              "// iree.metal.bda.v1[k].bogus=1\n"));
}

TEST_F(MetalExecutableFormatTest, RejectsBadRoot) {
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse("// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"
                              "// iree.metal.bda.v1[k].root=0,16\n"));
}

TEST_F(MetalExecutableFormatTest, ParsesWorkgroupStoragePool) {
  IREE_ASSERT_OK(
      Parse("// iree.metal.bda.v1[k].workgroup_size=256,1,1\n"
            "// iree.metal.bda.v1[k].root=0,32\n"
            "// iree.metal.bda.v1[k].constant_offset=32\n"
            "// iree.metal.bda.v1[k].constant_length=4\n"
            "// iree.metal.bda.v1[k].workgroup_storage_pool=40,41008\n"));
  ASSERT_EQ(info_.export_count, 1u);
  EXPECT_EQ(info_.exports[0].workgroup_storage_offset, 40u);
  EXPECT_EQ(info_.exports[0].workgroup_storage_byte_length, 41008u);
}

TEST_F(MetalExecutableFormatTest, DefaultsToThreadgroupWorkgroupStorage) {
  IREE_ASSERT_OK(Parse("// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"));
  ASSERT_EQ(info_.export_count, 1u);
  EXPECT_EQ(info_.exports[0].workgroup_storage_byte_length, 0u);
}

TEST_F(MetalExecutableFormatTest, RejectsBadWorkgroupStoragePool) {
  // The device address must be 8-byte aligned in the push block.
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse("// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"
            "// iree.metal.bda.v1[k].workgroup_storage_pool=36,1024\n"));
  // A record without bytes is malformed rather than a no-op.
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse("// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"
            "// iree.metal.bda.v1[k].workgroup_storage_pool=40,0\n"));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse("// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"
            "// iree.metal.bda.v1[k].workgroup_storage_pool=40,64\n"
            "// iree.metal.bda.v1[k].workgroup_storage_pool=48,64\n"));
  // The descriptor must not alias inline constants, including its slot count
  // after the base address.
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse("// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"
            "// iree.metal.bda.v1[k].root=0,32\n"
            "// iree.metal.bda.v1[k].constant_offset=32\n"
            "// iree.metal.bda.v1[k].constant_length=8\n"
            "// iree.metal.bda.v1[k].workgroup_storage_pool=32,64\n"));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse("// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"
            "// iree.metal.bda.v1[k].root=0,32\n"
            "// iree.metal.bda.v1[k].constant_offset=48\n"
            "// iree.metal.bda.v1[k].constant_length=4\n"
            "// iree.metal.bda.v1[k].workgroup_storage_pool=40,64\n"));
  // The per-dispatch record replaced by the pool is no longer accepted, so
  // kernels expecting a grid-sized allocation fail to load.
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse("// iree.metal.bda.v1[k].workgroup_size=1,1,1\n"
            "// iree.metal.bda.v1[k].workgroup_storage=40,64\n"));
}

TEST(MetalWorkgroupStoragePoolLayoutTest, CoversResidentThreadgroups) {
  iree_hal_metal_export_metadata_t metadata = {};
  metadata.workgroup_size[0] = 64;
  metadata.workgroup_size[1] = 1;
  metadata.workgroup_size[2] = 1;
  metadata.workgroup_storage_byte_length = 36864;
  // 40 cores of 3072 resident work-items hold 1920 threadgroups of 64.
  iree_hal_metal_workgroup_storage_pool_layout_t layout =
      iree_hal_metal_workgroup_storage_pool_layout(&metadata, 40 * 3072);
  EXPECT_EQ(layout.slot_count, 1920u);
  EXPECT_EQ(layout.occupancy_offset, 1920ull * 36864);
  EXPECT_EQ(layout.byte_length, 1920ull * 36864 + 1920ull * 4);

  // A partial threadgroup of capacity still gets a slot.
  metadata.workgroup_size[0] = 16;
  metadata.workgroup_size[1] = 4;
  metadata.workgroup_size[2] = 6;
  layout = iree_hal_metal_workgroup_storage_pool_layout(&metadata, 1000);
  EXPECT_EQ(layout.slot_count, 3u);

  // Every pool has at least one slot.
  layout = iree_hal_metal_workgroup_storage_pool_layout(&metadata, 0);
  EXPECT_EQ(layout.slot_count, 1u);
  EXPECT_EQ(layout.byte_length, 36864ull + 4);
}

TEST_F(MetalExecutableFormatTest, AcceptsTrailingNul) {
  std::string source = "// iree.metal.bda.v1[k].workgroup_size=1,1,1\n";
  source.push_back('\0');
  IREE_ASSERT_OK(Parse(source));
  EXPECT_EQ(info_.source.size, source.size() - 1);
}

}  // namespace
