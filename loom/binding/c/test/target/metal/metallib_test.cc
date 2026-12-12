// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdint>
#include <string>

#include "iree/testing/gtest.h"
#include "loomc/loomc.h"
#include "loomc/target/configured.h"
#include "test/util.h"

namespace {

using loomc::testing::HandlePtr;

using CompilerPtr = HandlePtr<loomc_compiler_t, loomc_compiler_release>;
using ContextPtr = HandlePtr<loomc_context_t, loomc_context_release>;
using ModulePtr = HandlePtr<loomc_module_t, loomc_module_release>;
using ResultPtr = HandlePtr<loomc_result_t, loomc_result_release>;
using SourcePtr = HandlePtr<loomc_source_t, loomc_source_release>;
using TargetEnvironmentPtr =
    HandlePtr<loomc_target_environment_t, loomc_target_environment_release>;
using WorkspacePtr = HandlePtr<loomc_workspace_t, loomc_workspace_release>;

constexpr char kSource[] = R"(
metal.target<apple10> @target

kernel.def target(@target) @fill() {
  %unit = index.constant 1 : index
  %width = index.constant 32 : index
  kernel.launch.config workgroups(%unit, %unit, %unit) workgroup_size(%width, %unit, %unit) : index
} launch(%output: buffer) {
  %origin = index.constant 0 : offset
  %lane0 = kernel.workitem.id<x> : index
  %lane = index.assume %lane0 [range(%lane0, 0, 31)] : index
  %out = buffer.view %output[%origin] : buffer -> view<32xi32>
  %value = index.cast %lane : index to i32
  view.store %value, %out[%lane] : i32, view<32xi32>
  kernel.return
}
)";

constexpr char kTripleMacOS[] = "air64_v28-apple-macosx26.0.0";
constexpr char kTripleVisionOS[] = "air64_v28-apple-xros26.0.0";
constexpr char kTripleVisionOSSimulator[] =
    "air64_v28-apple-xros26.0.0-simulator";

// Compiles kSource to |format|, or to the canonical format when it is empty,
// and returns the metallib container without the records that precede it.
void CompileLibrary(const char* format, std::string* out_library) {
  out_library->clear();
  loomc_target_environment_t* raw_environment = nullptr;
  LOOMC_ASSERT_OK(loomc_target_environment_create_configured(
      loomc_allocator_system(), &raw_environment));
  TargetEnvironmentPtr environment(raw_environment);

  const loomc_context_target_options_t target_options = {
      .type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS,
      .structure_size = sizeof(target_options),
      .next = nullptr,
      .target_environment = environment.get(),
  };
  const loomc_context_options_t context_options = {
      .type = LOOMC_STRUCTURE_TYPE_CONTEXT_OPTIONS,
      .structure_size = sizeof(context_options),
      .next = &target_options,
  };
  loomc_context_t* raw_context = nullptr;
  LOOMC_ASSERT_OK(loomc_context_create(&context_options,
                                       loomc_allocator_system(), &raw_context));
  ContextPtr context(raw_context);
  loomc_workspace_t* raw_workspace = nullptr;
  LOOMC_ASSERT_OK(loomc_workspace_create(nullptr, loomc_allocator_system(),
                                         &raw_workspace));
  WorkspacePtr workspace(raw_workspace);

  const loomc_source_options_t source_options = {
      .type = LOOMC_STRUCTURE_TYPE_SOURCE_OPTIONS,
      .structure_size = sizeof(source_options),
      .next = nullptr,
      .format = LOOMC_SOURCE_FORMAT_TEXT,
      .identifier = loomc_make_cstring_view("fill.loom"),
      .contents = loomc_make_byte_span(kSource, sizeof(kSource) - 1),
      .storage = LOOMC_SOURCE_STORAGE_COPY,
  };
  loomc_source_t* raw_source = nullptr;
  LOOMC_ASSERT_OK(loomc_source_create(&source_options, loomc_allocator_system(),
                                      &raw_source));
  SourcePtr source(raw_source);
  loomc_module_t* raw_module = nullptr;
  loomc_result_t* raw_result = nullptr;
  LOOMC_ASSERT_OK(loomc_module_deserialize_from_source(
      context.get(), workspace.get(), source.get(), nullptr,
      loomc_allocator_system(), &raw_module, &raw_result));
  ModulePtr module(raw_module);
  ResultPtr parse_result(raw_result);
  ASSERT_TRUE(loomc_result_succeeded(parse_result.get()));

  loomc_compiler_t* raw_compiler = nullptr;
  LOOMC_ASSERT_OK(loomc_compiler_create(
      context.get(), nullptr, loomc_allocator_system(), &raw_compiler));
  CompilerPtr compiler(raw_compiler);
  const loomc_emit_options_t emit_options = {
      .type = LOOMC_STRUCTURE_TYPE_EMIT_OPTIONS,
      .structure_size = sizeof(emit_options),
      .next = nullptr,
      .artifact_format = loomc_make_cstring_view(format),
  };
  const loomc_compile_artifact_options_t compile_options = {
      .type = LOOMC_STRUCTURE_TYPE_COMPILE_ARTIFACT_OPTIONS,
      .structure_size = sizeof(compile_options),
      .next = nullptr,
      .emit_options = &emit_options,
  };
  raw_result = nullptr;
  LOOMC_ASSERT_OK(loomc_compile_artifact(
      compiler.get(), workspace.get(), /*pass_program=*/nullptr, module.get(),
      &compile_options, loomc_allocator_system(), &raw_result));
  ResultPtr result(raw_result);
  ASSERT_TRUE(loomc_result_succeeded(result.get()));
  ASSERT_EQ(loomc_result_artifact_count(result.get()), 1u);

  loomc_byte_span_t contents = loomc_byte_span_empty();
  LOOMC_ASSERT_OK(loomc_byte_sequence_clone(
      loomc_result_artifact_at(result.get(), 0)->contents,
      loomc_allocator_system(), &contents));
  const std::string artifact(reinterpret_cast<const char*>(contents.data),
                             contents.data_length);
  loomc_allocator_free(loomc_allocator_system(), (void*)contents.data);
  const size_t library_offset = artifact.find("MTLB");
  ASSERT_NE(library_offset, std::string::npos);
  *out_library = artifact.substr(library_offset);
}

// Returns true when |library| holds the triple record of |triple|: the record
// code, the length and the characters, each as a 6-bit VBR at any bit offset.
bool NamesTriple(const std::string& library, const std::string& triple) {
  std::string record;
  auto append_vbr6 = [&](uint32_t value) {
    for (; value >= 32; value >>= 5) {
      for (int i = 0; i < 5; ++i) {
        record += '0' + ((value >> i) & 1);
      }
      record += '1';
    }
    for (int i = 0; i < 6; ++i) {
      record += '0' + ((value >> i) & 1);
    }
  };
  append_vbr6(/*MODULE_CODE_TRIPLE=*/2);
  append_vbr6(static_cast<uint32_t>(triple.size()));
  for (char character : triple) {
    append_vbr6(static_cast<uint8_t>(character));
  }
  std::string bits;
  for (char byte : library) {
    for (int i = 0; i < 8; ++i) {
      bits += '0' + ((static_cast<uint8_t>(byte) >> i) & 1);
    }
  }
  return bits.find(record) != std::string::npos;
}

// Expects the header's file flag and platform bytes and the module's triple.
void ExpectPlatform(const std::string& library, uint8_t file_flag,
                    uint8_t platform, const char* triple) {
  ASSERT_GT(library.size(), 16u);
  EXPECT_EQ(static_cast<uint8_t>(library[5]), file_flag);
  EXPECT_EQ(static_cast<uint8_t>(library[11]), platform);
  EXPECT_EQ(static_cast<uint8_t>(library[12]), 26);
  for (const char* other :
       {kTripleMacOS, kTripleVisionOS, kTripleVisionOSSimulator}) {
    EXPECT_EQ(NamesTriple(library, other), std::string(other) == triple)
        << other;
  }
}

TEST(MetallibFormatTest, MacOS) {
  std::string library;
  ASSERT_NO_FATAL_FAILURE(CompileLibrary("metallib", &library));
  ExpectPlatform(library, 0x80, 0x81, kTripleMacOS);
}

TEST(MetallibFormatTest, MacOSIsCanonical) {
  std::string library, canonical_library;
  ASSERT_NO_FATAL_FAILURE(CompileLibrary("metallib", &library));
  ASSERT_NO_FATAL_FAILURE(CompileLibrary("", &canonical_library));
  EXPECT_EQ(library, canonical_library);
}

TEST(MetallibFormatTest, VisionOS) {
  std::string library;
  ASSERT_NO_FATAL_FAILURE(CompileLibrary("metallib-visionos", &library));
  ExpectPlatform(library, 0x00, 0x8b, kTripleVisionOS);
}

TEST(MetallibFormatTest, VisionOSSimulator) {
  std::string library;
  ASSERT_NO_FATAL_FAILURE(
      CompileLibrary("metallib-visionos-simulator", &library));
  ExpectPlatform(library, 0x00, 0x8c, kTripleVisionOSSimulator);
}

}  // namespace
