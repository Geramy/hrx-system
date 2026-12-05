// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/journal.h"

#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "iree/base/api.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using ::testing::HasSubstr;
using ::testing::StartsWith;

static constexpr uint32_t kGrid[3] = {64, 1, 1};
static constexpr uint32_t kWorkgroup[3] = {256, 1, 1};

static std::string TempPath(const std::string& name) {
  const char* directory = std::getenv("TEST_TMPDIR");
  std::string path = directory && directory[0] ? directory : "/tmp";
  path += "/metal_journal_" + name + "_" + std::to_string(getpid()) + ".log";
  std::remove(path.c_str());
  return path;
}

static std::vector<std::string> ReadLines(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  std::stringstream stream;
  stream << file.rdbuf();
  const std::string contents = stream.str();
  // Every record, including the last, ends in a newline.
  EXPECT_TRUE(contents.empty() || contents.back() == '\n');
  std::vector<std::string> lines;
  std::string line;
  std::istringstream lines_stream(contents);
  while (std::getline(lines_stream, line)) {
    lines.push_back(line);
  }
  return lines;
}

static std::vector<std::string> LinesWithEvent(
    const std::vector<std::string>& lines, const std::string& event) {
  std::vector<std::string> result;
  for (const auto& line : lines) {
    if ((line + " ").find(" ev=" + event + " ") != std::string::npos) {
      result.push_back(line);
    }
  }
  return result;
}

static iree_hal_metal_journal_options_t Options(const std::string& path,
                                                int64_t watchdog_ms = 0,
                                                int64_t repeat_ms = 5000) {
  iree_hal_metal_journal_options_t options;
  iree_hal_metal_journal_options_parse(nullptr, nullptr, nullptr, nullptr,
                                       nullptr, "0", &options);
  options.path = iree_make_string_view(path.data(), path.size());
  options.watchdog_threshold = iree_make_duration_ms(watchdog_ms);
  options.watchdog_repeat = iree_make_duration_ms(repeat_ms);
  return options;
}

TEST(MetalJournalOptionsTest, DefaultsLeaveTheJournalOff) {
  iree_hal_metal_journal_options_t options;
  iree_hal_metal_journal_options_parse(nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, &options);
  EXPECT_FALSE(iree_hal_metal_journal_options_enabled(&options));
  EXPECT_EQ(options.sync_mode, IREE_HAL_METAL_JOURNAL_SYNC_NONE);
  EXPECT_EQ(options.watchdog_threshold, iree_make_duration_ms(2000));
  EXPECT_EQ(options.watchdog_repeat, iree_make_duration_ms(5000));
  EXPECT_FALSE(options.debug_groups);
  EXPECT_TRUE(options.emit_os_log);

  iree_hal_metal_journal_options_parse("", nullptr, nullptr, nullptr, nullptr,
                                       nullptr, &options);
  EXPECT_FALSE(iree_hal_metal_journal_options_enabled(&options));
}

TEST(MetalJournalOptionsTest, ParsesEnvironmentValues) {
  iree_hal_metal_journal_options_t options;
  iree_hal_metal_journal_options_parse("/tmp/j.log", "1", "250", "0", "true",
                                       "off", &options);
  EXPECT_TRUE(iree_hal_metal_journal_options_enabled(&options));
  EXPECT_EQ(options.sync_mode, IREE_HAL_METAL_JOURNAL_SYNC_FSYNC);
  EXPECT_EQ(options.watchdog_threshold, iree_make_duration_ms(250));
  EXPECT_EQ(options.watchdog_repeat, IREE_DURATION_INFINITE);
  EXPECT_TRUE(options.debug_groups);
  EXPECT_FALSE(options.emit_os_log);

  iree_hal_metal_journal_options_parse("/tmp/j.log", "FULL", "0", "750", "0",
                                       "1", &options);
  EXPECT_EQ(options.sync_mode, IREE_HAL_METAL_JOURNAL_SYNC_FULL);
  EXPECT_EQ(options.watchdog_threshold, 0);
  EXPECT_EQ(options.watchdog_repeat, iree_make_duration_ms(750));
  EXPECT_FALSE(options.debug_groups);
  EXPECT_TRUE(options.emit_os_log);

  // Malformed durations keep their defaults.
  iree_hal_metal_journal_options_parse("/tmp/j.log", "maybe", "2s", "-1",
                                       nullptr, nullptr, &options);
  EXPECT_EQ(options.sync_mode, IREE_HAL_METAL_JOURNAL_SYNC_NONE);
  EXPECT_EQ(options.watchdog_threshold, iree_make_duration_ms(2000));
  EXPECT_EQ(options.watchdog_repeat, iree_make_duration_ms(5000));
}

TEST(MetalJournalSubmissionTest, DeduplicatesKernelsAndKeepsLeadingGrids) {
  iree_hal_metal_journal_submission_t submission;
  iree_hal_metal_journal_submission_initialize("execute", &submission);
  iree_hal_metal_journal_submission_add_dispatch(
      &submission, IREE_SV("scan_i32"), kGrid, kWorkgroup, false);
  iree_hal_metal_journal_submission_add_dispatch(&submission, IREE_SV("reduce"),
                                                 kGrid, kWorkgroup, true);
  iree_hal_metal_journal_submission_add_dispatch(
      &submission, IREE_SV("scan_i32"), kGrid, kWorkgroup, false);
  std::vector<std::string> names;
  for (int i = 0; i < 10; ++i) {
    names.push_back("k" + std::to_string(i));
  }
  for (const auto& name : names) {
    iree_hal_metal_journal_submission_add_dispatch(
        &submission, iree_make_string_view(name.data(), name.size()), kGrid,
        kWorkgroup, false);
  }
  submission.fill_count = 2;
  submission.copy_count = 1;
  EXPECT_EQ(submission.dispatch_count, 13u);
  EXPECT_EQ(submission.kernel_count,
            (iree_host_size_t)IREE_HAL_METAL_JOURNAL_MAX_KERNELS);
  EXPECT_EQ(submission.kernels[0].count, 2u);
  // Two named kernels and k0..k5 fill the table; k6..k9 overflow.
  EXPECT_EQ(submission.overflow_dispatch_count, 4u);
  EXPECT_EQ(submission.grid_count,
            (iree_host_size_t)IREE_HAL_METAL_JOURNAL_MAX_GRIDS);
  EXPECT_TRUE(submission.grids[1].indirect);

  char summary[IREE_HAL_METAL_JOURNAL_SUMMARY_LENGTH];
  iree_hal_metal_journal_format_summary(&submission, summary, sizeof(summary));
  EXPECT_STREQ(
      summary,
      "scan_i32*2,reduce*1,k0*1,k1*1,k2*1,k3*1,k4*1,k5*1,+4,@fill*2,@copy*1");

  // The summary always fits and terminates in a small buffer.
  char small[12];
  EXPECT_EQ(
      iree_hal_metal_journal_format_summary(&submission, small, sizeof(small)),
      11u);
  EXPECT_STREQ(small, "scan_i32*2,");
}

TEST(MetalJournalSubmissionTest, FormatsLabels) {
  iree_hal_metal_journal_ticket_t ticket = {7, -1, 0};
  iree_hal_metal_journal_submission_t submission;
  iree_hal_metal_journal_submission_initialize("transfer", &submission);
  char label[64];
  iree_hal_metal_journal_format_label(&ticket, &submission, label,
                                      sizeof(label));
  EXPECT_STREQ(label, "loom#7 transfer");
  iree_hal_metal_journal_submission_add_dispatch(
      &submission, IREE_SV("scan_i32"), kGrid, kWorkgroup, false);
  iree_hal_metal_journal_format_label(&ticket, &submission, label,
                                      sizeof(label));
  EXPECT_STREQ(label, "loom#7 scan_i32*1");
}

TEST(MetalJournalTest, OpenFailureIsReported) {
  const std::string path = "/nonexistent-loom-directory/journal.log";
  iree_hal_metal_journal_options_t options = Options(path);
  iree_hal_metal_journal_t* journal = nullptr;
  iree_status_t status = iree_hal_metal_journal_create(
      &options, iree_allocator_system(), &journal);
  EXPECT_FALSE(iree_status_is_ok(status));
  EXPECT_EQ(journal, nullptr);
  iree_status_free(status);
}

TEST(MetalJournalTest, ExpandsProcessIdInPath) {
  const std::string pattern = TempPath("pid") + ".%p";
  const std::string expected = TempPath("pid") + "." + std::to_string(getpid());
  iree_hal_metal_journal_options_t options = Options(pattern);
  iree_hal_metal_journal_t* journal = nullptr;
  IREE_ASSERT_OK(iree_hal_metal_journal_create(
      &options, iree_allocator_system(), &journal));
  iree_hal_metal_journal_record_drain_begin(journal, 0);
  iree_hal_metal_journal_destroy(journal);
  EXPECT_EQ(ReadLines(expected).size(), 1u);
  std::remove(expected.c_str());
}

// Writes one of every record and checks the lines a post-mortem reader needs.
TEST(MetalJournalTest, RecordsSubmissionLifecycle) {
  const std::string path = TempPath("lifecycle");
  iree_hal_metal_journal_options_t options = Options(path);
  iree_hal_metal_journal_t* journal = nullptr;
  IREE_ASSERT_OK(iree_hal_metal_journal_create(
      &options, iree_allocator_system(), &journal));

  const iree_hal_metal_journal_device_info_t device_info = {
      IREE_SV("Apple M5 Max"), IREE_SV("applegpu_g17s"),
      IREE_SV("apple10"),      IREE_SV("Version 26.2 (Build 25C56)"),
      0x100000abcull,          40,
      103079215104ull,
  };
  iree_hal_metal_journal_record_device_create(journal, &device_info);

  const iree_string_view_t export_names[] = {IREE_SV("scan_i32"),
                                             IREE_SV("reduce")};
  const iree_hal_metal_journal_executable_info_t executable_info = {
      iree_hal_metal_journal_hash_bytes(iree_make_const_byte_span("MTLB", 4)),
      4,
      2,
      export_names,
      sizeof(export_names[0]),
      iree_make_duration_ms(3),
      iree_make_duration_ms(12),
      IREE_STATUS_OK,
  };
  EXPECT_GT(
      iree_hal_metal_journal_record_executable_load(journal, &executable_info),
      0u);

  iree_hal_metal_journal_record_defer(journal, 41, "gpu", "semaphore_wait", 1);
  iree_hal_metal_journal_record_resume(journal, 41, iree_make_duration_ms(5),
                                       IREE_STATUS_OK);

  iree_hal_metal_journal_submission_t submission;
  iree_hal_metal_journal_submission_initialize("execute", &submission);
  submission.epoch = 41;
  submission.wait_count = 1;
  submission.encoded_wait_count = 1;
  submission.signal_count = 1;
  submission.inflight_count = 3;
  submission.bound_bytes = 4096;
  iree_hal_metal_journal_submission_add_dispatch(
      &submission, IREE_SV("scan_i32"), kGrid, kWorkgroup, false);
  iree_hal_metal_journal_submission_add_dispatch(&submission, IREE_SV("reduce"),
                                                 kGrid, kWorkgroup, true);
  const uint32_t kEmptyGrid[3] = {0, 1, 1};
  iree_hal_metal_journal_submission_add_dispatch(
      &submission, IREE_SV("scan_i32"), kEmptyGrid, kWorkgroup, false);
  submission.barrier_count = 1;

  iree_hal_metal_journal_ticket_t ok_ticket =
      iree_hal_metal_journal_begin(journal);
  iree_hal_metal_journal_record_commit(journal, &ok_ticket, &submission);
  iree_hal_metal_journal_ticket_t failed_ticket =
      iree_hal_metal_journal_begin(journal);
  EXPECT_EQ(failed_ticket.sequence, ok_ticket.sequence + 1);
  iree_hal_metal_journal_record_commit(journal, &failed_ticket, &submission);
  iree_hal_metal_journal_record_commit_slow(journal, &failed_ticket,
                                            iree_make_duration_ms(25));

  iree_hal_metal_journal_completion_t ok = {};
  ok.status = "completed";
  ok.status_code = IREE_STATUS_OK;
  ok.gpu_start_seconds = 1000.25;
  ok.gpu_end_seconds = 1000.2515;
  iree_hal_metal_journal_record_complete(journal, &ok_ticket, &ok);

  iree_hal_metal_journal_completion_t failed = {};
  failed.status = "error";
  failed.status_code = IREE_STATUS_INTERNAL;
  failed.error_domain = "MTLCommandBufferErrorDomain";
  failed.error_code = 2;
  failed.error_description = "Caused GPU \"Timeout\" Error\n(00000002)";
  failed.encoder_states = "loom#2:faulted[reduce]";
  iree_hal_metal_journal_record_complete(journal, &failed_ticket, &failed);

  iree_hal_metal_journal_ticket_t abandoned =
      iree_hal_metal_journal_begin(journal);
  iree_status_t abandon_status = iree_make_status(
      IREE_STATUS_RESOURCE_EXHAUSTED, "binding 3 of export 'probe' too short");
  iree_hal_metal_journal_record_abandon(journal, &abandoned, abandon_status);
  iree_status_free(abandon_status);
  iree_hal_metal_journal_record_drain_begin(journal, 0);
  iree_hal_metal_journal_record_drain_end(journal, iree_make_duration_ms(1));
  iree_hal_metal_journal_record_device_destroy(journal);
  iree_hal_metal_journal_destroy(journal);

  const std::vector<std::string> lines = ReadLines(path);
  ASSERT_EQ(lines.size(), 13u);
  for (const auto& line : lines) {
    // Printed so the format can be reviewed from the test log.
    std::printf("%s\n", line.c_str());
    EXPECT_THAT(line, StartsWith("loom.metal.v1 ts="));
    EXPECT_THAT(line, HasSubstr(" pid=" + std::to_string(getpid()) + " "));
    EXPECT_LE(line.size() + 1,
              (size_t)IREE_HAL_METAL_JOURNAL_MAX_RECORD_LENGTH);
  }

  const auto device = LinesWithEvent(lines, "device_create");
  ASSERT_EQ(device.size(), 1u);
  EXPECT_THAT(
      device[0],
      HasSubstr(" name=\"Apple M5 Max\" arch=applegpu_g17s family=apple10 "
                "registry_id=0x100000abc cores=40 "));
  EXPECT_THAT(device[0], HasSubstr(" proc="));

  const auto executable = LinesWithEvent(lines, "executable_load");
  ASSERT_EQ(executable.size(), 1u);
  EXPECT_THAT(executable[0],
              HasSubstr(" exports=2 load_us=3000 compile_us=12000 status=OK "
                        "names=scan_i32,reduce"));

  const auto commits = LinesWithEvent(lines, "commit");
  ASSERT_EQ(commits.size(), 2u);
  EXPECT_THAT(
      commits[0],
      HasSubstr(" seq=" + std::to_string(ok_ticket.sequence) +
                " queue=0 epoch=41 origin=execute dispatches=3 fills=0 "
                "copies=0 updates=0 barriers=1 empty=1 indirect=1 "
                "bound_bytes=4096 waits=1 "
                "gpu_waits=1 signals=1 inflight=3 watched=0 "
                "kernels=scan_i32*2,reduce*1 "
                "grids=scan_i32:64x1x1/256x1x1;reduce:indirect/256x1x1;"
                "scan_i32:0x1x1/256x1x1"));

  const auto completes = LinesWithEvent(lines, "complete");
  ASSERT_EQ(completes.size(), 2u);
  EXPECT_THAT(completes[0],
              HasSubstr(" seq=" + std::to_string(ok_ticket.sequence) +
                        " status=completed hal_status=OK latency_us="));
  EXPECT_THAT(completes[0],
              HasSubstr(" gpu_start_s=1000.250000 gpu_end_s=1000.251500 "
                        "gpu_us=1500 host_s="));
  EXPECT_THAT(completes[1], HasSubstr(" status=error hal_status=INTERNAL "));
  EXPECT_THAT(
      completes[1],
      HasSubstr(" error_domain=MTLCommandBufferErrorDomain error_code=2 "
                "error=\"Caused GPU \\\"Timeout\\\" Error\\n(00000002)\" "
                "encoders=loom#2:faulted[reduce]"));

  EXPECT_THAT(LinesWithEvent(lines, "commit_slow")[0],
              HasSubstr(" commit_us=25000"));
  EXPECT_THAT(LinesWithEvent(lines, "abandon")[0],
              HasSubstr(" status=RESOURCE_EXHAUSTED"));
  EXPECT_THAT(LinesWithEvent(lines, "abandon")[0],
              HasSubstr("binding 3 of export 'probe' too short"));
  EXPECT_THAT(LinesWithEvent(lines, "defer")[0],
              HasSubstr(" epoch=41 op=gpu reason=semaphore_wait waits=1"));
  EXPECT_THAT(LinesWithEvent(lines, "resume")[0],
              HasSubstr(" epoch=41 waited_us=5000 status=OK"));
  EXPECT_THAT(LinesWithEvent(lines, "drain_end")[0],
              HasSubstr(" waited_us=1000"));
  EXPECT_THAT(
      LinesWithEvent(lines, "device_destroy")[0],
      HasSubstr(" commits=2 completes=2 errors=1 unretired=0 unwatched=0"));
  std::remove(path.c_str());
}

TEST(MetalJournalTest, TruncatesOversizedRecords) {
  const std::string path = TempPath("truncate");
  iree_hal_metal_journal_options_t options = Options(path);
  iree_hal_metal_journal_t* journal = nullptr;
  IREE_ASSERT_OK(iree_hal_metal_journal_create(
      &options, iree_allocator_system(), &journal));
  std::vector<std::string> names;
  for (int i = 0; i < 200; ++i) {
    names.push_back("kernel_with_a_long_descriptive_name_" + std::to_string(i));
  }
  std::vector<iree_string_view_t> views;
  for (const auto& name : names) {
    views.push_back(iree_make_string_view(name.data(), name.size()));
  }
  iree_hal_metal_journal_executable_info_t info = {};
  info.export_count = views.size();
  info.export_names = views.data();
  info.export_name_stride = sizeof(views[0]);
  iree_hal_metal_journal_record_executable_load(journal, &info);
  iree_hal_metal_journal_record_drain_begin(journal, 1);
  iree_hal_metal_journal_destroy(journal);

  const std::vector<std::string> lines = ReadLines(path);
  ASSERT_EQ(lines.size(), 2u);
  EXPECT_LE(lines[0].size() + 1,
            (size_t)IREE_HAL_METAL_JOURNAL_MAX_RECORD_LENGTH);
  EXPECT_THAT(lines[0], HasSubstr(" exports=200 "));
  EXPECT_EQ(lines[0].substr(lines[0].size() - 12), " truncated=1");
  EXPECT_THAT(lines[1], HasSubstr(" ev=drain_begin inflight=1"));
  std::remove(path.c_str());
}

// The full histogram splits across records without breaking an entry, and
// every entry appears exactly once in first-dispatch order.
TEST(MetalJournalTest, KernelHistogramSplitsAcrossRecords) {
  const std::string path = TempPath("kernel_histogram");
  iree_hal_metal_journal_options_t options = Options(path, 0, 0);
  iree_hal_metal_journal_t* journal = nullptr;
  IREE_ASSERT_OK(iree_hal_metal_journal_create(
      &options, iree_allocator_system(), &journal));
  std::vector<std::string> names;
  std::vector<iree_hal_metal_journal_kernel_count_t> kernels;
  for (int i = 0; i < 120; ++i) {
    names.push_back("flash_next_kernel_with_a_long_name_" + std::to_string(i));
  }
  for (int i = 0; i < 120; ++i) {
    kernels.push_back({iree_make_string_view(names[i].data(), names[i].size()),
                       static_cast<uint32_t>(i + 1)});
  }
  iree_hal_metal_journal_record_kernels(journal, 7, 7260, kernels.size(),
                                        kernels.data());
  iree_hal_metal_journal_destroy(journal);

  const auto records = LinesWithEvent(ReadLines(path), "kernels");
  ASSERT_GT(records.size(), 1u);
  std::string joined;
  for (size_t i = 0; i < records.size(); ++i) {
    EXPECT_THAT(records[i], HasSubstr(" seq=7 part=" + std::to_string(i) +
                                      " dispatches=7260 distinct=120 list="));
    EXPECT_LE(records[i].size(),
              static_cast<size_t>(IREE_HAL_METAL_JOURNAL_MAX_RECORD_LENGTH));
    EXPECT_EQ(records[i].find(" truncated=1"), std::string::npos);
    const size_t list = records[i].find(" list=") + 6;
    joined += (joined.empty() ? "" : ",") + records[i].substr(list);
  }
  std::string expected;
  for (int i = 0; i < 120; ++i) {
    expected += (i ? "," : "") + names[i] + "*" + std::to_string(i + 1);
  }
  EXPECT_EQ(joined, expected);
  std::remove(path.c_str());
}

// Drives the watchdog policy with explicit times; the 60 s threshold keeps
// the watchdog thread itself from reporting during the test.
TEST(MetalJournalTest, WatchdogReportsAndRepeats) {
  const std::string path = TempPath("watchdog_policy");
  iree_hal_metal_journal_options_t options =
      Options(path, /*watchdog_ms=*/60000,
              /*repeat_ms=*/10000);
  iree_hal_metal_journal_t* journal = nullptr;
  IREE_ASSERT_OK(iree_hal_metal_journal_create(
      &options, iree_allocator_system(), &journal));
  iree_hal_metal_journal_submission_t submission;
  iree_hal_metal_journal_submission_initialize("dispatch", &submission);
  iree_hal_metal_journal_submission_add_dispatch(
      &submission, IREE_SV("atomics_contention"), kGrid, kWorkgroup, false);
  iree_hal_metal_journal_ticket_t ticket =
      iree_hal_metal_journal_begin(journal);
  iree_hal_metal_journal_record_commit(journal, &ticket, &submission);
  ASSERT_GE(ticket.slot, 0);
  const iree_time_t t0 = ticket.commit_time;
  const iree_duration_t s = iree_make_duration_ms(1000);
  EXPECT_EQ(iree_hal_metal_journal_check_inflight(journal, t0 + 59 * s), 0u);
  EXPECT_EQ(iree_hal_metal_journal_check_inflight(journal, t0 + 60 * s), 1u);
  EXPECT_EQ(iree_hal_metal_journal_check_inflight(journal, t0 + 65 * s), 0u);
  EXPECT_EQ(iree_hal_metal_journal_check_inflight(journal, t0 + 70 * s), 1u);
  iree_hal_metal_journal_completion_t completion = {};
  completion.status = "completed";
  iree_hal_metal_journal_record_complete(journal, &ticket, &completion);
  EXPECT_EQ(iree_hal_metal_journal_check_inflight(journal, t0 + 200 * s), 0u);
  iree_hal_metal_journal_destroy(journal);

  const std::vector<std::string> lines = ReadLines(path);
  const auto reports = LinesWithEvent(lines, "watchdog");
  ASSERT_EQ(reports.size(), 2u);
  for (const auto& line : reports) {
    std::printf("%s\n", line.c_str());
  }
  const std::string seq = " seq=" + std::to_string(ticket.sequence) + " ";
  EXPECT_THAT(reports[0], HasSubstr(" level=WARNING" + seq +
                                    "age_ms=60000 report=1 inflight=1 "
                                    "kernels=atomics_contention*1"));
  EXPECT_THAT(reports[1], HasSubstr(seq + "age_ms=70000 report=2 "));
  EXPECT_THAT(LinesWithEvent(lines, "complete")[0],
              HasSubstr(" watchdog_reports=2 kernels=atomics_contention*1"));
  EXPECT_THAT(LinesWithEvent(lines, "commit")[0], HasSubstr(" watched=1 "));
  std::remove(path.c_str());
}

TEST(MetalJournalTest, WatchdogThreadReportsStalledCommandBuffer) {
  const std::string path = TempPath("watchdog_thread");
  iree_hal_metal_journal_options_t options = Options(path, /*watchdog_ms=*/20,
                                                     /*repeat_ms=*/60000);
  iree_hal_metal_journal_t* journal = nullptr;
  IREE_ASSERT_OK(iree_hal_metal_journal_create(
      &options, iree_allocator_system(), &journal));
  iree_hal_metal_journal_submission_t submission;
  iree_hal_metal_journal_submission_initialize("dispatch", &submission);
  iree_hal_metal_journal_submission_add_dispatch(&submission, IREE_SV("spin"),
                                                 kGrid, kWorkgroup, false);
  iree_hal_metal_journal_ticket_t ticket =
      iree_hal_metal_journal_begin(journal);
  iree_hal_metal_journal_record_commit(journal, &ticket, &submission);
  bool reported = false;
  for (int i = 0; i < 500 && !reported; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    reported = !LinesWithEvent(ReadLines(path), "watchdog").empty();
  }
  EXPECT_TRUE(reported);
  iree_hal_metal_journal_completion_t completion = {};
  completion.status = "completed";
  iree_hal_metal_journal_record_complete(journal, &ticket, &completion);
  iree_hal_metal_journal_destroy(journal);
  std::remove(path.c_str());
}

// Several journals (as from several devices or processes) appending to one
// file from many threads produce only whole records.
TEST(MetalJournalTest, ConcurrentWritersKeepRecordsWhole) {
  const std::string path = TempPath("concurrent");
  iree_hal_metal_journal_options_t options = Options(path);
  iree_hal_metal_journal_t* journals[2] = {nullptr, nullptr};
  for (auto*& journal : journals) {
    IREE_ASSERT_OK(iree_hal_metal_journal_create(
        &options, iree_allocator_system(), &journal));
  }
  constexpr int kThreads = 4;
  constexpr int kRecordsPerThread = 250;
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      iree_hal_metal_journal_t* journal = journals[t % 2];
      iree_hal_metal_journal_submission_t submission;
      iree_hal_metal_journal_submission_initialize("execute", &submission);
      iree_hal_metal_journal_submission_add_dispatch(
          &submission, IREE_SV("concurrent_kernel"), kGrid, kWorkgroup, false);
      for (int i = 0; i < kRecordsPerThread; ++i) {
        iree_hal_metal_journal_ticket_t ticket =
            iree_hal_metal_journal_begin(journal);
        iree_hal_metal_journal_record_commit(journal, &ticket, &submission);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (auto* journal : journals) {
    iree_hal_metal_journal_destroy(journal);
  }
  const std::vector<std::string> lines = ReadLines(path);
  ASSERT_EQ(lines.size(), (size_t)(kThreads * kRecordsPerThread));
  for (const auto& line : lines) {
    ASSERT_THAT(line, StartsWith("loom.metal.v1 ts="));
    ASSERT_EQ(line.find("loom.metal.v1", 1), std::string::npos);
    ASSERT_THAT(line, HasSubstr(" grids=concurrent_kernel:64x1x1/256x1x1"));
  }
  std::remove(path.c_str());
}

}  // namespace
