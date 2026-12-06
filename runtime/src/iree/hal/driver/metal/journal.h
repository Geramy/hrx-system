// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_METAL_JOURNAL_H_
#define IREE_HAL_DRIVER_METAL_JOURNAL_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

//===----------------------------------------------------------------------===//
// Metal submission journal
//===----------------------------------------------------------------------===//
//
// A crash-safe, line-oriented record of what a Metal device sent to the GPU,
// for identifying the command buffer and kernels in flight when the GPU or the
// host stops responding. Nothing is recorded unless LOOM_METAL_JOURNAL names a
// file; with it unset the driver holds a NULL journal and pays one branch per
// submission.
//
// Environment:
//   LOOM_METAL_JOURNAL=<path>        Enables the journal. "%p" in the path is
//                                    replaced by the process id.
//   LOOM_METAL_JOURNAL_SYNC=1|full   fsync (1) or F_FULLFSYNC (full) after
//                                    every record. Without it a record
//                                    survives a process crash but a kernel
//                                    panic or power loss can drop the records
//                                    still in the page cache. Watchdog and
//                                    device records are always flushed with
//                                    F_FULLFSYNC.
//   LOOM_METAL_JOURNAL_WATCHDOG_MS=<n>
//                                    Reports command buffers in flight longer
//                                    than n ms (default 2000, 0 disables).
//   LOOM_METAL_JOURNAL_WATCHDOG_REPEAT_MS=<n>
//                                    Interval between repeated reports of the
//                                    same command buffer (default 5000).
//   LOOM_METAL_JOURNAL_DEBUG_GROUPS=1
//                                    Wraps every dispatch in a Metal debug
//                                    group named after its kernel, so Metal
//                                    error reports and GPU captures name the
//                                    faulting dispatch.
//   LOOM_METAL_JOURNAL_OSLOG=0       Disables the os_log/os_signpost mirror of
//                                    every record (subsystem dev.loom.metal).
//
// Each record is one line written with a single write(2) to an O_APPEND file
// descriptor, so records from several processes sharing a path never
// interleave within a line. A record is a sequence of space-separated
// key=value fields; values containing spaces, quotes, '=' or control
// characters are double-quoted with backslash escapes. Every record begins:
//   loom.metal.v1 ts=<UTC wall time> mono_ns=<iree_time_now> mach=<ticks>
//       pid=<pid> dev=<process-local device ordinal> ev=<event>
//
// Events: device_create, device_destroy, executable_load, commit,
// commit_slow, complete, abandon, watchdog, defer, resume, drain_begin,
// drain_end. A commit record is written immediately before
// -[MTLCommandBuffer commit], so a commit without a matching complete
// identifies work that was handed to the GPU and never retired.

// Records whose formatted length exceeds this are truncated and marked
// truncated=1.
#define IREE_HAL_METAL_JOURNAL_MAX_RECORD_LENGTH 2048

// Distinct kernels named per submission; further kernels are counted in
// |overflow_dispatch_count|.
#define IREE_HAL_METAL_JOURNAL_MAX_KERNELS 8

// Dispatch grids recorded per submission, in dispatch order.
#define IREE_HAL_METAL_JOURNAL_MAX_GRIDS 4

// Bytes of the compact kernel summary kept for the watchdog and labels.
#define IREE_HAL_METAL_JOURNAL_SUMMARY_LENGTH 256

// Command buffers tracked by the in-flight watchdog at once. Commits beyond
// this are journaled but not watched (their commit record says watched=0).
#define IREE_HAL_METAL_JOURNAL_INFLIGHT_CAPACITY 256

typedef enum iree_hal_metal_journal_sync_mode_e {
  // write(2) only: survives process termination.
  IREE_HAL_METAL_JOURNAL_SYNC_NONE = 0,
  // fsync(2) after each record.
  IREE_HAL_METAL_JOURNAL_SYNC_FSYNC = 1,
  // fcntl(F_FULLFSYNC) after each record (fsync where unavailable).
  IREE_HAL_METAL_JOURNAL_SYNC_FULL = 2,
} iree_hal_metal_journal_sync_mode_t;

typedef struct iree_hal_metal_journal_options_t {
  // Journal file path; empty disables the journal. Borrowed.
  iree_string_view_t path;
  iree_hal_metal_journal_sync_mode_t sync_mode;
  // In-flight age reported by the watchdog; zero disables the watchdog.
  iree_duration_t watchdog_threshold;
  // Minimum interval between reports of the same command buffer.
  iree_duration_t watchdog_repeat;
  // Wrap dispatches in Metal debug groups.
  bool debug_groups;
  // Mirror records to os_log and command buffer lifetimes to os_signpost.
  bool emit_os_log;
} iree_hal_metal_journal_options_t;

// Parses option values as they appear in the environment. NULL means unset.
void iree_hal_metal_journal_options_parse(
    const char* path, const char* sync, const char* watchdog_ms,
    const char* watchdog_repeat_ms, const char* debug_groups,
    const char* os_log, iree_hal_metal_journal_options_t* out_options);

// Reads the LOOM_METAL_JOURNAL* environment variables.
void iree_hal_metal_journal_options_from_environment(
    iree_hal_metal_journal_options_t* out_options);

// Returns true when |options| enables the journal.
static inline bool iree_hal_metal_journal_options_enabled(
    const iree_hal_metal_journal_options_t* options) {
  return !iree_string_view_is_empty(options->path);
}

typedef struct iree_hal_metal_journal_t iree_hal_metal_journal_t;

// Opens the journal file and starts the watchdog. Fails when the file cannot
// be opened: a requested journal that silently records nothing would defeat
// its purpose.
iree_status_t iree_hal_metal_journal_create(
    const iree_hal_metal_journal_options_t* options,
    iree_allocator_t host_allocator, iree_hal_metal_journal_t** out_journal);

// Stops the watchdog and closes the file. NULL is ignored.
void iree_hal_metal_journal_destroy(iree_hal_metal_journal_t* journal);

// Returns true when dispatches should be wrapped in debug groups.
bool iree_hal_metal_journal_debug_groups(
    const iree_hal_metal_journal_t* journal);

//===----------------------------------------------------------------------===//
// Device and executable records
//===----------------------------------------------------------------------===//

typedef struct iree_hal_metal_journal_device_info_t {
  iree_string_view_t name;
  iree_string_view_t architecture;
  // Newest Apple GPU family supported, e.g. "apple9".
  iree_string_view_t gpu_family;
  iree_string_view_t os_version;
  uint64_t registry_id;
  uint32_t gpu_core_count;
  uint64_t recommended_working_set_bytes;
} iree_hal_metal_journal_device_info_t;

void iree_hal_metal_journal_record_device_create(
    iree_hal_metal_journal_t* journal,
    const iree_hal_metal_journal_device_info_t* info);

// Records totals and the number of command buffers still unretired.
void iree_hal_metal_journal_record_device_destroy(
    iree_hal_metal_journal_t* journal);

typedef struct iree_hal_metal_journal_executable_info_t {
  // FNV-1a 64-bit hash of the metallib bytes.
  uint64_t library_hash;
  uint64_t library_length;
  iree_host_size_t export_count;
  // Export (entry point) names; |export_count| entries, stride
  // |export_name_stride| bytes from |export_names|.
  const iree_string_view_t* export_names;
  iree_host_size_t export_name_stride;
  // newLibraryWithData duration.
  iree_duration_t library_load_duration;
  // Total pipeline creation duration (function lookup, pipeline state
  // compilation and workgroup storage allocation) over every export.
  iree_duration_t pipeline_compile_duration;
  // Status of the load; nonzero records a failed load.
  iree_status_code_t status_code;
} iree_hal_metal_journal_executable_info_t;

// Records an executable load and returns its process-local executable id.
uint64_t iree_hal_metal_journal_record_executable_load(
    iree_hal_metal_journal_t* journal,
    const iree_hal_metal_journal_executable_info_t* info);

// Returns the FNV-1a 64-bit hash of |data|.
uint64_t iree_hal_metal_journal_hash_bytes(iree_const_byte_span_t data);

//===----------------------------------------------------------------------===//
// Command buffer records
//===----------------------------------------------------------------------===//

typedef struct iree_hal_metal_journal_kernel_count_t {
  iree_string_view_t name;
  uint32_t count;
} iree_hal_metal_journal_kernel_count_t;

typedef struct iree_hal_metal_journal_grid_t {
  iree_string_view_t name;
  uint32_t workgroup_count[3];
  uint32_t workgroup_size[3];
  // The workgroup count is read from a buffer by the GPU.
  bool indirect;
} iree_hal_metal_journal_grid_t;

// Summary of one MTLCommandBuffer. Names are borrowed until the commit record
// is written; the journal copies what it keeps.
typedef struct iree_hal_metal_journal_submission_t {
  // HAL entry point that produced the work: "execute", "dispatch" or
  // "transfer", or "barrier", "alloca" or "dealloca" for a command buffer
  // holding only the event waits and signals of that queue operation.
  const char* origin;
  uint32_t queue_ordinal;
  // Queue epoch of the operation; matches defer/resume records.
  uint64_t epoch;
  uint32_t dispatch_count;
  uint32_t fill_count;
  uint32_t update_count;
  uint32_t copy_count;
  uint32_t barrier_count;
  iree_host_size_t kernel_count;
  iree_hal_metal_journal_kernel_count_t
      kernels[IREE_HAL_METAL_JOURNAL_MAX_KERNELS];
  // Dispatches of kernels beyond IREE_HAL_METAL_JOURNAL_MAX_KERNELS.
  uint32_t overflow_dispatch_count;
  // Direct dispatches with a zero workgroup count in any dimension. They run
  // no work but still occupy a command and, at a wave start, a barrier.
  uint32_t empty_dispatch_count;
  // Dispatches whose workgroup counts are read on the GPU.
  uint32_t indirect_dispatch_count;
  iree_host_size_t grid_count;
  iree_hal_metal_journal_grid_t grids[IREE_HAL_METAL_JOURNAL_MAX_GRIDS];
  // Sum of the byte lengths of every dispatch binding.
  uint64_t bound_bytes;
  uint32_t wait_count;
  // Waits encoded as GPU event waits rather than resolved on the host.
  uint32_t encoded_wait_count;
  uint32_t signal_count;
  // Command buffers already in flight on the queue before this one.
  int32_t inflight_count;
} iree_hal_metal_journal_submission_t;

void iree_hal_metal_journal_submission_initialize(
    const char* origin, iree_hal_metal_journal_submission_t* out_submission);

// Counts one dispatch of |name|, deduplicating by name, and records its grid
// while fewer than IREE_HAL_METAL_JOURNAL_MAX_GRIDS have been recorded.
// Writes the complete dispatch-kernel histogram of the submission with
// sequence |sequence| as one or more "kernels" records (part=i), each holding
// "name*count" entries in first-dispatch order. Emitted once per recording so
// replays cost nothing; the commit record names only the first kernels.
void iree_hal_metal_journal_record_kernels(
    iree_hal_metal_journal_t* journal, uint64_t sequence,
    uint32_t dispatch_count, iree_host_size_t kernel_count,
    const iree_hal_metal_journal_kernel_count_t* kernels);

void iree_hal_metal_journal_submission_add_dispatch(
    iree_hal_metal_journal_submission_t* submission, iree_string_view_t name,
    const uint32_t workgroup_count[3], const uint32_t workgroup_size[3],
    bool indirect);

// Formats the compact kernel summary: "a*2,b*1" (dispatch counts), then
// "+N" for overflow dispatches, then "@fill*n", "@copy*n", "@update*n" for
// builtin transfers. Always NUL-terminates; returns the length written.
iree_host_size_t iree_hal_metal_journal_format_summary(
    const iree_hal_metal_journal_submission_t* submission, char* buffer,
    iree_host_size_t capacity);

// Identifies one command buffer from begin through completion.
typedef struct iree_hal_metal_journal_ticket_t {
  uint64_t sequence;
  // Index into the in-flight table, or -1 when not watched.
  int32_t slot;
  iree_time_t commit_time;
} iree_hal_metal_journal_ticket_t;

// Assigns the next sequence number. No record is written.
iree_hal_metal_journal_ticket_t iree_hal_metal_journal_begin(
    iree_hal_metal_journal_t* journal);

// Formats the label applied to the MTLCommandBuffer and its encoder:
// "loom#<sequence> <summary>". Always NUL-terminates.
void iree_hal_metal_journal_format_label(
    const iree_hal_metal_journal_ticket_t* ticket,
    const iree_hal_metal_journal_submission_t* submission, char* buffer,
    iree_host_size_t capacity);

// Writes the commit record and registers the command buffer with the
// watchdog. Call immediately before -[MTLCommandBuffer commit].
void iree_hal_metal_journal_record_commit(
    iree_hal_metal_journal_t* journal, iree_hal_metal_journal_ticket_t* ticket,
    const iree_hal_metal_journal_submission_t* submission);

// Records that -[MTLCommandBuffer commit] (including the queue commit lock)
// took |duration|. Callers report only durations worth attention.
void iree_hal_metal_journal_record_commit_slow(
    iree_hal_metal_journal_t* journal,
    const iree_hal_metal_journal_ticket_t* ticket, iree_duration_t duration);

// Records a submission that was assigned a ticket but failed before commit,
// with the code and formatted message of |status|, which stays owned by the
// caller.
void iree_hal_metal_journal_record_abandon(
    iree_hal_metal_journal_t* journal,
    const iree_hal_metal_journal_ticket_t* ticket, iree_status_t status);

typedef struct iree_hal_metal_journal_completion_t {
  // MTLCommandBufferStatus name: "completed", "error", ...
  const char* status;
  // HAL status published to the signal semaphores.
  iree_status_code_t status_code;
  // NSError fields when the command buffer failed; NULL otherwise.
  const char* error_domain;
  int64_t error_code;
  const char* error_description;
  // Per-encoder execution states from MTLCommandBufferEncoderInfoErrorKey,
  // preformatted; NULL when unavailable.
  const char* encoder_states;
  // MTLCommandBuffer GPU and kernel times, in seconds on the
  // mach_absolute_time clock. Zero when Metal did not report them.
  double gpu_start_seconds;
  double gpu_end_seconds;
  double kernel_start_seconds;
  double kernel_end_seconds;
} iree_hal_metal_journal_completion_t;

// Writes the complete record and removes the command buffer from the
// watchdog. Safe to call from Metal completion handler threads.
void iree_hal_metal_journal_record_complete(
    iree_hal_metal_journal_t* journal,
    const iree_hal_metal_journal_ticket_t* ticket,
    const iree_hal_metal_journal_completion_t* completion);

//===----------------------------------------------------------------------===//
// Queue blocking points
//===----------------------------------------------------------------------===//

// Records a queue operation that cannot issue yet. |reason| is a short token
// such as "semaphore_wait" or "pool_capacity".
void iree_hal_metal_journal_record_defer(iree_hal_metal_journal_t* journal,
                                         uint64_t epoch, const char* operation,
                                         const char* reason,
                                         uint32_t wait_count);

// Records that a deferred operation resumed after |waited|.
void iree_hal_metal_journal_record_resume(iree_hal_metal_journal_t* journal,
                                          uint64_t epoch,
                                          iree_duration_t waited,
                                          iree_status_code_t status_code);

// Records the start and end of queue teardown waiting for in-flight work.
void iree_hal_metal_journal_record_drain_begin(
    iree_hal_metal_journal_t* journal, int32_t inflight_count);
void iree_hal_metal_journal_record_drain_end(iree_hal_metal_journal_t* journal,
                                             iree_duration_t waited);

//===----------------------------------------------------------------------===//
// Watchdog
//===----------------------------------------------------------------------===//

// Writes a watchdog record for every watched command buffer older than the
// threshold at |now| that has not been reported within the repeat interval.
// Returns the number of records written. The watchdog thread calls this
// periodically; it is exposed so the policy can be exercised with a chosen
// clock.
iree_host_size_t iree_hal_metal_journal_check_inflight(
    iree_hal_metal_journal_t* journal, iree_time_t now);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_METAL_JOURNAL_H_
