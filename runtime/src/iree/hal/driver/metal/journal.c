// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/journal.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach/mach_time.h>
#include <os/log.h>
#include <os/signpost.h>
#endif  // __APPLE__

#include "iree/base/internal/atomics.h"
#include "iree/base/threading/mutex.h"
#include "iree/base/threading/notification.h"
#include "iree/base/threading/thread.h"

#define IREE_HAL_METAL_JOURNAL_DEFAULT_WATCHDOG_MS 2000
#define IREE_HAL_METAL_JOURNAL_DEFAULT_WATCHDOG_REPEAT_MS 5000

// Sequence numbers, device ordinals, and executable ids are unique within the
// process so records from several devices sharing a journal file stay
// distinguishable and signpost ids never collide.
static iree_atomic_int64_t iree_hal_metal_journal_next_sequence = 0;
static iree_atomic_int32_t iree_hal_metal_journal_next_device_ordinal = 0;
static iree_atomic_int64_t iree_hal_metal_journal_next_executable_id = 0;

//===----------------------------------------------------------------------===//
// Options
//===----------------------------------------------------------------------===//

static bool iree_hal_metal_journal_value_is(const char* value,
                                            const char* token) {
  return iree_string_view_equal_case(iree_make_cstring_view(value),
                                     iree_make_cstring_view(token));
}

static bool iree_hal_metal_journal_value_is_true(const char* value) {
  return value && (iree_hal_metal_journal_value_is(value, "1") ||
                   iree_hal_metal_journal_value_is(value, "true") ||
                   iree_hal_metal_journal_value_is(value, "yes") ||
                   iree_hal_metal_journal_value_is(value, "on"));
}

static bool iree_hal_metal_journal_value_is_false(const char* value) {
  return value && (iree_hal_metal_journal_value_is(value, "0") ||
                   iree_hal_metal_journal_value_is(value, "false") ||
                   iree_hal_metal_journal_value_is(value, "no") ||
                   iree_hal_metal_journal_value_is(value, "off"));
}

// Parses a decimal millisecond count; returns |default_ms| when unset or
// malformed.
static uint64_t iree_hal_metal_journal_parse_ms(const char* value,
                                                uint64_t default_ms) {
  if (!value || !value[0]) {
    return default_ms;
  }
  uint64_t result = 0;
  for (const char* p = value; *p; ++p) {
    if (*p < '0' || *p > '9' || result > UINT64_MAX / 10 / 1000000) {
      return default_ms;
    }
    result = result * 10 + (uint64_t)(*p - '0');
  }
  return result;
}

void iree_hal_metal_journal_options_parse(
    const char* path, const char* sync, const char* watchdog_ms,
    const char* watchdog_repeat_ms, const char* debug_groups,
    const char* os_log, iree_hal_metal_journal_options_t* out_options) {
  memset(out_options, 0, sizeof(*out_options));
  out_options->path =
      path ? iree_make_cstring_view(path) : iree_string_view_empty();
  if (sync && (iree_hal_metal_journal_value_is(sync, "full") ||
               iree_hal_metal_journal_value_is(sync, "2"))) {
    out_options->sync_mode = IREE_HAL_METAL_JOURNAL_SYNC_FULL;
  } else if (iree_hal_metal_journal_value_is_true(sync) ||
             (sync && iree_hal_metal_journal_value_is(sync, "fsync"))) {
    out_options->sync_mode = IREE_HAL_METAL_JOURNAL_SYNC_FSYNC;
  } else {
    out_options->sync_mode = IREE_HAL_METAL_JOURNAL_SYNC_NONE;
  }
  out_options->watchdog_threshold =
      iree_make_duration_ms((int64_t)iree_hal_metal_journal_parse_ms(
          watchdog_ms, IREE_HAL_METAL_JOURNAL_DEFAULT_WATCHDOG_MS));
  const uint64_t repeat_ms = iree_hal_metal_journal_parse_ms(
      watchdog_repeat_ms, IREE_HAL_METAL_JOURNAL_DEFAULT_WATCHDOG_REPEAT_MS);
  // Zero reports each command buffer once.
  out_options->watchdog_repeat = repeat_ms
                                     ? iree_make_duration_ms((int64_t)repeat_ms)
                                     : IREE_DURATION_INFINITE;
  out_options->debug_groups =
      iree_hal_metal_journal_value_is_true(debug_groups);
  out_options->emit_os_log = !iree_hal_metal_journal_value_is_false(os_log);
}

void iree_hal_metal_journal_options_from_environment(
    iree_hal_metal_journal_options_t* out_options) {
  iree_hal_metal_journal_options_parse(
      getenv("LOOM_METAL_JOURNAL"), getenv("LOOM_METAL_JOURNAL_SYNC"),
      getenv("LOOM_METAL_JOURNAL_WATCHDOG_MS"),
      getenv("LOOM_METAL_JOURNAL_WATCHDOG_REPEAT_MS"),
      getenv("LOOM_METAL_JOURNAL_DEBUG_GROUPS"),
      getenv("LOOM_METAL_JOURNAL_OSLOG"), out_options);
}

//===----------------------------------------------------------------------===//
// Record formatting
//===----------------------------------------------------------------------===//

// Bytes kept free at the end of a record for the truncation marker and
// newline.
#define IREE_HAL_METAL_JOURNAL_RECORD_RESERVE 16

typedef struct iree_hal_metal_journal_line_t {
  iree_host_size_t length;
  bool truncated;
  char data[IREE_HAL_METAL_JOURNAL_MAX_RECORD_LENGTH];
} iree_hal_metal_journal_line_t;

static iree_host_size_t iree_hal_metal_journal_line_capacity(void) {
  return IREE_HAL_METAL_JOURNAL_MAX_RECORD_LENGTH -
         IREE_HAL_METAL_JOURNAL_RECORD_RESERVE;
}

static void iree_hal_metal_journal_line_append(
    iree_hal_metal_journal_line_t* line, const char* data,
    iree_host_size_t length) {
  if (line->truncated) {
    return;
  }
  const iree_host_size_t available =
      iree_hal_metal_journal_line_capacity() - line->length;
  if (length > available) {
    length = available;
    line->truncated = true;
  }
  memcpy(line->data + line->length, data, length);
  line->length += length;
}

static void iree_hal_metal_journal_line_append_char(
    iree_hal_metal_journal_line_t* line, char c) {
  iree_hal_metal_journal_line_append(line, &c, 1);
}

IREE_PRINTF_ATTRIBUTE(2, 3)
static void iree_hal_metal_journal_line_appendf(
    iree_hal_metal_journal_line_t* line, const char* format, ...) {
  if (line->truncated) {
    return;
  }
  const iree_host_size_t available =
      iree_hal_metal_journal_line_capacity() - line->length;
  va_list args;
  va_start(args, format);
  // One extra byte for the terminator iree_vsnprintf always writes; the
  // reserve guarantees it exists.
  const int written =
      iree_vsnprintf(line->data + line->length, available + 1, format, args);
  va_end(args);
  if (written < 0) {
    line->truncated = true;
  } else if ((iree_host_size_t)written > available) {
    line->length += available;
    line->truncated = true;
  } else {
    line->length += (iree_host_size_t)written;
  }
}

static bool iree_hal_metal_journal_needs_quotes(iree_string_view_t value) {
  if (value.size == 0) {
    return true;
  }
  for (iree_host_size_t i = 0; i < value.size; ++i) {
    const unsigned char c = (unsigned char)value.data[i];
    if (c <= ' ' || c == '"' || c == '=' || c == '\\' || c == 0x7F) {
      return true;
    }
  }
  return false;
}

static void iree_hal_metal_journal_line_append_value(
    iree_hal_metal_journal_line_t* line, iree_string_view_t value) {
  if (!iree_hal_metal_journal_needs_quotes(value)) {
    iree_hal_metal_journal_line_append(line, value.data, value.size);
    return;
  }
  iree_hal_metal_journal_line_append_char(line, '"');
  for (iree_host_size_t i = 0; i < value.size; ++i) {
    const unsigned char c = (unsigned char)value.data[i];
    switch (c) {
      case '"':
        iree_hal_metal_journal_line_append(line, "\\\"", 2);
        break;
      case '\\':
        iree_hal_metal_journal_line_append(line, "\\\\", 2);
        break;
      case '\n':
        iree_hal_metal_journal_line_append(line, "\\n", 2);
        break;
      case '\r':
        iree_hal_metal_journal_line_append(line, "\\r", 2);
        break;
      case '\t':
        iree_hal_metal_journal_line_append(line, "\\t", 2);
        break;
      default:
        if (c < ' ' || c == 0x7F) {
          iree_hal_metal_journal_line_appendf(line, "\\x%02x", c);
        } else {
          iree_hal_metal_journal_line_append_char(line, (char)c);
        }
        break;
    }
  }
  iree_hal_metal_journal_line_append_char(line, '"');
}

static void iree_hal_metal_journal_line_append_string(
    iree_hal_metal_journal_line_t* line, const char* key,
    iree_string_view_t value) {
  iree_hal_metal_journal_line_appendf(line, " %s=", key);
  iree_hal_metal_journal_line_append_value(line, value);
}

static void iree_hal_metal_journal_line_append_cstring(
    iree_hal_metal_journal_line_t* line, const char* key, const char* value) {
  iree_hal_metal_journal_line_append_string(
      line, key,
      value ? iree_make_cstring_view(value) : iree_string_view_empty());
}

static void iree_hal_metal_journal_line_append_u64(
    iree_hal_metal_journal_line_t* line, const char* key, uint64_t value) {
  iree_hal_metal_journal_line_appendf(line, " %s=%" PRIu64, key, value);
}

static void iree_hal_metal_journal_line_append_i64(
    iree_hal_metal_journal_line_t* line, const char* key, int64_t value) {
  iree_hal_metal_journal_line_appendf(line, " %s=%" PRId64, key, value);
}

// Appends a duration in microseconds.
static void iree_hal_metal_journal_line_append_us(
    iree_hal_metal_journal_line_t* line, const char* key,
    iree_duration_t duration) {
  iree_hal_metal_journal_line_append_i64(line, key, duration / 1000);
}

static void iree_hal_metal_journal_line_finish(
    iree_hal_metal_journal_line_t* line) {
  // The reserve holds the marker and newline even when content filled the
  // capacity.
  if (line->truncated) {
    static const char kMarker[] = " truncated=1";
    memcpy(line->data + line->length, kMarker, sizeof(kMarker) - 1);
    line->length += sizeof(kMarker) - 1;
  }
  line->data[line->length++] = '\n';
}

//===----------------------------------------------------------------------===//
// Journal
//===----------------------------------------------------------------------===//

typedef struct iree_hal_metal_journal_inflight_t {
  bool used;
  uint64_t sequence;
  iree_time_t commit_time;
  iree_time_t next_report_time;
  uint32_t report_count;
  char summary[IREE_HAL_METAL_JOURNAL_SUMMARY_LENGTH];
} iree_hal_metal_journal_inflight_t;

struct iree_hal_metal_journal_t {
  iree_allocator_t host_allocator;
  int fd;
  iree_hal_metal_journal_sync_mode_t sync_mode;
  iree_duration_t watchdog_threshold;
  iree_duration_t watchdog_repeat;
  bool debug_groups;
  bool emit_os_log;
  int32_t device_ordinal;
  int32_t pid;

  iree_atomic_int64_t commit_count;
  iree_atomic_int64_t complete_count;
  iree_atomic_int64_t error_count;
  iree_atomic_int64_t unwatched_count;

  // Guards |inflight| and |inflight_count|.
  iree_slim_mutex_t inflight_mutex;
  int32_t inflight_count;
  iree_hal_metal_journal_inflight_t
      inflight[IREE_HAL_METAL_JOURNAL_INFLIGHT_CAPACITY];

  iree_thread_t* watchdog_thread;
  iree_notification_t watchdog_notification;
  iree_atomic_int32_t watchdog_exit;

#if defined(__APPLE__)
  os_log_t log;
  os_log_t signpost_log;
#endif  // __APPLE__

  // + trailing NUL-terminated path
  char* path;
};

static uint64_t iree_hal_metal_journal_mach_now(void) {
#if defined(__APPLE__)
  return mach_absolute_time();
#else
  return 0;
#endif  // __APPLE__
}

// Converts mach ticks to seconds, the clock MTLCommandBuffer GPU times use.
static double iree_hal_metal_journal_mach_seconds(uint64_t ticks) {
#if defined(__APPLE__)
  static mach_timebase_info_data_t timebase;
  if (timebase.denom == 0) {
    mach_timebase_info(&timebase);
  }
  return (double)ticks * (double)timebase.numer / (double)timebase.denom * 1e-9;
#else
  return 0.0;
#endif  // __APPLE__
}

static void iree_hal_metal_journal_line_begin(
    iree_hal_metal_journal_t* journal, const char* event,
    iree_hal_metal_journal_line_t* out_line) {
  out_line->length = 0;
  out_line->truncated = false;
  struct timespec wall;
  clock_gettime(CLOCK_REALTIME, &wall);
  struct tm utc;
  gmtime_r(&wall.tv_sec, &utc);
  char wall_text[32];
  strftime(wall_text, sizeof(wall_text), "%Y-%m-%dT%H:%M:%S", &utc);
  iree_hal_metal_journal_line_appendf(
      out_line,
      "loom.metal.v1 ts=%s.%06ldZ mono_ns=%" PRId64 " mach=%" PRIu64
      " pid=%d dev=%d ev=%s",
      wall_text, (long)(wall.tv_nsec / 1000), (int64_t)iree_time_now(),
      iree_hal_metal_journal_mach_now(), (int)journal->pid,
      (int)journal->device_ordinal, event);
}

static void iree_hal_metal_journal_sync(
    iree_hal_metal_journal_t* journal,
    iree_hal_metal_journal_sync_mode_t mode) {
  switch (mode) {
    case IREE_HAL_METAL_JOURNAL_SYNC_NONE:
      break;
    case IREE_HAL_METAL_JOURNAL_SYNC_FSYNC:
      fsync(journal->fd);
      break;
    case IREE_HAL_METAL_JOURNAL_SYNC_FULL:
#if defined(F_FULLFSYNC)
      if (fcntl(journal->fd, F_FULLFSYNC) == 0) {
        break;
      }
#endif  // F_FULLFSYNC
      fsync(journal->fd);
      break;
  }
}

typedef enum iree_hal_metal_journal_severity_e {
  IREE_HAL_METAL_JOURNAL_SEVERITY_INFO = 0,
  IREE_HAL_METAL_JOURNAL_SEVERITY_ERROR,
} iree_hal_metal_journal_severity_t;

// Writes |line| with one write(2) where the kernel allows it, flushes per
// |minimum_sync| or the journal's mode (whichever is stronger), and mirrors
// the record to os_log.
static void iree_hal_metal_journal_emit(
    iree_hal_metal_journal_t* journal, iree_hal_metal_journal_line_t* line,
    iree_hal_metal_journal_sync_mode_t minimum_sync,
    iree_hal_metal_journal_severity_t severity) {
  iree_hal_metal_journal_line_finish(line);
  const char* data = line->data;
  iree_host_size_t remaining = line->length;
  while (remaining) {
    const ssize_t written = write(journal->fd, data, remaining);
    if (written < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    data += written;
    remaining -= (iree_host_size_t)written;
  }
  iree_hal_metal_journal_sync(journal,
                              iree_max(minimum_sync, journal->sync_mode));
#if defined(__APPLE__)
  if (journal->emit_os_log) {
    // Default and error messages are persisted by logd and survive reboots;
    // the record is public so `log show` prints it unredacted.
    const os_log_type_t type = severity == IREE_HAL_METAL_JOURNAL_SEVERITY_ERROR
                                   ? OS_LOG_TYPE_ERROR
                                   : OS_LOG_TYPE_DEFAULT;
    os_log_with_type(journal->log, type, "%{public}.*s",
                     (int)(line->length - 1), line->data);
  }
#else
  (void)severity;
#endif  // __APPLE__
}

static void iree_hal_metal_journal_signal_watchdog_exit(
    iree_hal_metal_journal_t* journal) {
  iree_atomic_store(&journal->watchdog_exit, 1, iree_memory_order_release);
  iree_notification_post(&journal->watchdog_notification, IREE_ALL_WAITERS);
}

static bool iree_hal_metal_journal_watchdog_exit_requested(void* arg) {
  iree_hal_metal_journal_t* journal = (iree_hal_metal_journal_t*)arg;
  return iree_atomic_load(&journal->watchdog_exit, iree_memory_order_acquire) !=
         0;
}

static int iree_hal_metal_journal_watchdog_main(void* arg) {
  iree_hal_metal_journal_t* journal = (iree_hal_metal_journal_t*)arg;
  // Polls at half the shorter interval so reports lag by at most that much.
  iree_duration_t period = journal->watchdog_threshold;
  if (journal->watchdog_repeat != IREE_DURATION_INFINITE) {
    period = iree_min(period, journal->watchdog_repeat);
  }
  period = iree_min(iree_max(period / 2, iree_make_duration_ms(10)),
                    iree_make_duration_ms(1000));
  while (
      !iree_notification_await(&journal->watchdog_notification,
                               iree_hal_metal_journal_watchdog_exit_requested,
                               journal, iree_make_timeout_ns(period))) {
    iree_hal_metal_journal_check_inflight(journal, iree_time_now());
  }
  return 0;
}

// Copies |path| into |storage| replacing each "%p" with |pid|.
static void iree_hal_metal_journal_expand_path(iree_string_view_t path,
                                               int32_t pid, char* storage,
                                               iree_host_size_t capacity) {
  char pid_text[16];
  const int pid_length =
      iree_snprintf(pid_text, sizeof(pid_text), "%d", (int)pid);
  iree_host_size_t length = 0;
  for (iree_host_size_t i = 0; i < path.size && length + 1 < capacity; ++i) {
    if (path.data[i] == '%' && i + 1 < path.size && path.data[i + 1] == 'p') {
      for (int j = 0; j < pid_length && length + 1 < capacity; ++j) {
        storage[length++] = pid_text[j];
      }
      ++i;
    } else {
      storage[length++] = path.data[i];
    }
  }
  storage[length] = 0;
}

iree_status_t iree_hal_metal_journal_create(
    const iree_hal_metal_journal_options_t* options,
    iree_allocator_t host_allocator, iree_hal_metal_journal_t** out_journal) {
  IREE_ASSERT_ARGUMENT(options);
  IREE_ASSERT_ARGUMENT(out_journal);
  *out_journal = NULL;
  if (!iree_hal_metal_journal_options_enabled(options)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal journal path is empty");
  }
  const int32_t pid = (int32_t)getpid();
  // Each "%p" (two bytes) expands to at most ten digits.
  const iree_host_size_t path_capacity = options->path.size * 5 + 1;
  iree_hal_metal_journal_t* journal = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*journal) + path_capacity, (void**)&journal));
  memset(journal, 0, sizeof(*journal));
  journal->host_allocator = host_allocator;
  journal->fd = -1;
  journal->sync_mode = options->sync_mode;
  journal->watchdog_threshold = options->watchdog_threshold;
  journal->watchdog_repeat = options->watchdog_repeat;
  journal->debug_groups = options->debug_groups;
  journal->emit_os_log = options->emit_os_log;
  journal->pid = pid;
  journal->device_ordinal =
      iree_atomic_fetch_add(&iree_hal_metal_journal_next_device_ordinal, 1,
                            iree_memory_order_relaxed);
  journal->path = (char*)journal + sizeof(*journal);
  iree_hal_metal_journal_expand_path(options->path, pid, journal->path,
                                     path_capacity);
  iree_slim_mutex_initialize(&journal->inflight_mutex);
  iree_notification_initialize(&journal->watchdog_notification);

  iree_status_t status = iree_ok_status();
  journal->fd =
      open(journal->path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
  if (journal->fd < 0) {
    status = iree_make_status(
        iree_status_code_from_errno(errno),
        "failed to open Metal journal '%s' (LOOM_METAL_JOURNAL): %s",
        journal->path, strerror(errno));
  }
#if defined(__APPLE__)
  if (iree_status_is_ok(status) && journal->emit_os_log) {
    journal->log = os_log_create("dev.loom.metal", "journal");
    journal->signpost_log = os_log_create("dev.loom.metal", "command_buffer");
  }
#endif  // __APPLE__
  if (iree_status_is_ok(status) && journal->watchdog_threshold > 0) {
    iree_thread_create_params_t params;
    memset(&params, 0, sizeof(params));
    params.name = IREE_SV("loom-metal-journal-watchdog");
    status =
        iree_thread_create(iree_hal_metal_journal_watchdog_main, journal,
                           params, host_allocator, &journal->watchdog_thread);
  }
  if (iree_status_is_ok(status)) {
    *out_journal = journal;
  } else {
    iree_hal_metal_journal_destroy(journal);
  }
  return status;
}

void iree_hal_metal_journal_destroy(iree_hal_metal_journal_t* journal) {
  if (!journal) {
    return;
  }
  if (journal->watchdog_thread) {
    iree_hal_metal_journal_signal_watchdog_exit(journal);
    iree_thread_join(journal->watchdog_thread);
    iree_thread_release(journal->watchdog_thread);
  }
  if (journal->fd >= 0) {
    iree_hal_metal_journal_sync(journal, IREE_HAL_METAL_JOURNAL_SYNC_FULL);
    close(journal->fd);
  }
#if defined(__APPLE__)
  if (journal->log) {
    os_release(journal->log);
  }
  if (journal->signpost_log) {
    os_release(journal->signpost_log);
  }
#endif  // __APPLE__
  iree_notification_deinitialize(&journal->watchdog_notification);
  iree_slim_mutex_deinitialize(&journal->inflight_mutex);
  iree_allocator_free(journal->host_allocator, journal);
}

bool iree_hal_metal_journal_debug_groups(
    const iree_hal_metal_journal_t* journal) {
  return journal && journal->debug_groups;
}

static const char* iree_hal_metal_journal_sync_mode_name(
    iree_hal_metal_journal_sync_mode_t mode) {
  switch (mode) {
    case IREE_HAL_METAL_JOURNAL_SYNC_FSYNC:
      return "fsync";
    case IREE_HAL_METAL_JOURNAL_SYNC_FULL:
      return "full";
    default:
      return "none";
  }
}

//===----------------------------------------------------------------------===//
// Device and executable records
//===----------------------------------------------------------------------===//

void iree_hal_metal_journal_record_device_create(
    iree_hal_metal_journal_t* journal,
    const iree_hal_metal_journal_device_info_t* info) {
  iree_hal_metal_journal_line_t line;
  iree_hal_metal_journal_line_begin(journal, "device_create", &line);
  const char* process_name = getprogname();
  iree_hal_metal_journal_line_append_cstring(&line, "proc", process_name);
  iree_hal_metal_journal_line_append_string(&line, "name", info->name);
  iree_hal_metal_journal_line_append_string(&line, "arch", info->architecture);
  iree_hal_metal_journal_line_append_string(&line, "family", info->gpu_family);
  iree_hal_metal_journal_line_appendf(&line, " registry_id=0x%" PRIx64,
                                      info->registry_id);
  iree_hal_metal_journal_line_append_u64(&line, "cores", info->gpu_core_count);
  iree_hal_metal_journal_line_append_u64(&line, "working_set_bytes",
                                         info->recommended_working_set_bytes);
  iree_hal_metal_journal_line_append_string(&line, "os", info->os_version);
  iree_hal_metal_journal_line_append_cstring(&line, "journal", journal->path);
  iree_hal_metal_journal_line_append_cstring(
      &line, "sync", iree_hal_metal_journal_sync_mode_name(journal->sync_mode));
  iree_hal_metal_journal_line_append_i64(&line, "watchdog_ms",
                                         journal->watchdog_threshold / 1000000);
  iree_hal_metal_journal_line_append_u64(&line, "debug_groups",
                                         journal->debug_groups ? 1 : 0);
  iree_hal_metal_journal_emit(journal, &line, IREE_HAL_METAL_JOURNAL_SYNC_FULL,
                              IREE_HAL_METAL_JOURNAL_SEVERITY_INFO);
}

void iree_hal_metal_journal_record_device_destroy(
    iree_hal_metal_journal_t* journal) {
  const int64_t commits =
      iree_atomic_load(&journal->commit_count, iree_memory_order_acquire);
  const int64_t completes =
      iree_atomic_load(&journal->complete_count, iree_memory_order_acquire);
  iree_hal_metal_journal_line_t line;
  iree_hal_metal_journal_line_begin(journal, "device_destroy", &line);
  iree_hal_metal_journal_line_append_i64(&line, "commits", commits);
  iree_hal_metal_journal_line_append_i64(&line, "completes", completes);
  iree_hal_metal_journal_line_append_i64(
      &line, "errors",
      iree_atomic_load(&journal->error_count, iree_memory_order_acquire));
  iree_hal_metal_journal_line_append_i64(&line, "unretired",
                                         commits - completes);
  iree_hal_metal_journal_line_append_i64(
      &line, "unwatched",
      iree_atomic_load(&journal->unwatched_count, iree_memory_order_acquire));
  iree_hal_metal_journal_emit(journal, &line, IREE_HAL_METAL_JOURNAL_SYNC_FULL,
                              IREE_HAL_METAL_JOURNAL_SEVERITY_INFO);
}

uint64_t iree_hal_metal_journal_hash_bytes(iree_const_byte_span_t data) {
  uint64_t hash = 0xCBF29CE484222325ull;
  for (iree_host_size_t i = 0; i < data.data_length; ++i) {
    hash ^= data.data[i];
    hash *= 0x100000001B3ull;
  }
  return hash;
}

uint64_t iree_hal_metal_journal_record_executable_load(
    iree_hal_metal_journal_t* journal,
    const iree_hal_metal_journal_executable_info_t* info) {
  const uint64_t executable_id = (uint64_t)iree_atomic_fetch_add(
                                     &iree_hal_metal_journal_next_executable_id,
                                     1, iree_memory_order_relaxed) +
                                 1;
  iree_hal_metal_journal_line_t line;
  iree_hal_metal_journal_line_begin(journal, "executable_load", &line);
  iree_hal_metal_journal_line_append_u64(&line, "exe", executable_id);
  iree_hal_metal_journal_line_appendf(&line, " hash=0x%016" PRIx64,
                                      info->library_hash);
  iree_hal_metal_journal_line_append_u64(&line, "bytes", info->library_length);
  iree_hal_metal_journal_line_append_u64(&line, "exports", info->export_count);
  iree_hal_metal_journal_line_append_us(&line, "load_us",
                                        info->library_load_duration);
  iree_hal_metal_journal_line_append_us(&line, "compile_us",
                                        info->pipeline_compile_duration);
  iree_hal_metal_journal_line_append_cstring(
      &line, "status", iree_status_code_string(info->status_code));
  // Names go last so truncation only shortens the name list.
  char names[IREE_HAL_METAL_JOURNAL_MAX_RECORD_LENGTH];
  iree_host_size_t names_length = 0;
  for (iree_host_size_t i = 0; i < info->export_count; ++i) {
    const iree_string_view_t* name =
        (const iree_string_view_t*)((const uint8_t*)info->export_names +
                                    i * info->export_name_stride);
    if (names_length + name->size + 2 > sizeof(names)) {
      break;
    }
    if (i) {
      names[names_length++] = ',';
    }
    memcpy(names + names_length, name->data, name->size);
    names_length += name->size;
  }
  iree_hal_metal_journal_line_append_string(
      &line, "names", iree_make_string_view(names, names_length));
  iree_hal_metal_journal_emit(journal, &line, IREE_HAL_METAL_JOURNAL_SYNC_NONE,
                              info->status_code == IREE_STATUS_OK
                                  ? IREE_HAL_METAL_JOURNAL_SEVERITY_INFO
                                  : IREE_HAL_METAL_JOURNAL_SEVERITY_ERROR);
  return executable_id;
}

//===----------------------------------------------------------------------===//
// Command buffer records
//===----------------------------------------------------------------------===//

void iree_hal_metal_journal_submission_initialize(
    const char* origin, iree_hal_metal_journal_submission_t* out_submission) {
  memset(out_submission, 0, sizeof(*out_submission));
  out_submission->origin = origin;
}

void iree_hal_metal_journal_submission_add_dispatch(
    iree_hal_metal_journal_submission_t* submission, iree_string_view_t name,
    const uint32_t workgroup_count[3], const uint32_t workgroup_size[3],
    bool indirect) {
  ++submission->dispatch_count;
  if (indirect) {
    ++submission->indirect_dispatch_count;
  } else if (!workgroup_count[0] || !workgroup_count[1] ||
             !workgroup_count[2]) {
    ++submission->empty_dispatch_count;
  }
  iree_host_size_t i = 0;
  for (; i < submission->kernel_count; ++i) {
    if (iree_string_view_equal(submission->kernels[i].name, name)) {
      ++submission->kernels[i].count;
      break;
    }
  }
  if (i == submission->kernel_count) {
    if (submission->kernel_count < IREE_HAL_METAL_JOURNAL_MAX_KERNELS) {
      submission->kernels[submission->kernel_count++] =
          (iree_hal_metal_journal_kernel_count_t){.name = name, .count = 1};
    } else {
      ++submission->overflow_dispatch_count;
    }
  }
  if (submission->grid_count < IREE_HAL_METAL_JOURNAL_MAX_GRIDS) {
    iree_hal_metal_journal_grid_t* grid =
        &submission->grids[submission->grid_count++];
    grid->name = name;
    memcpy(grid->workgroup_count, workgroup_count,
           sizeof(grid->workgroup_count));
    memcpy(grid->workgroup_size, workgroup_size, sizeof(grid->workgroup_size));
    grid->indirect = indirect;
  }
}

iree_host_size_t iree_hal_metal_journal_format_summary(
    const iree_hal_metal_journal_submission_t* submission, char* buffer,
    iree_host_size_t capacity) {
  if (!capacity) {
    return 0;
  }
  iree_host_size_t length = 0;
  buffer[0] = 0;
#define IREE_HAL_METAL_JOURNAL_SUMMARY_APPEND(...)                           \
  do {                                                                       \
    if (length + 1 < capacity) {                                             \
      const int n =                                                          \
          iree_snprintf(buffer + length, capacity - length, __VA_ARGS__);    \
      length = n < 0 ? length                                                \
                     : iree_min(length + (iree_host_size_t)n, capacity - 1); \
    }                                                                        \
  } while (0)
  for (iree_host_size_t i = 0; i < submission->kernel_count; ++i) {
    const iree_hal_metal_journal_kernel_count_t* kernel =
        &submission->kernels[i];
    IREE_HAL_METAL_JOURNAL_SUMMARY_APPEND("%s%.*s*%u", length ? "," : "",
                                          (int)kernel->name.size,
                                          kernel->name.data, kernel->count);
  }
  if (submission->overflow_dispatch_count) {
    IREE_HAL_METAL_JOURNAL_SUMMARY_APPEND("%s+%u", length ? "," : "",
                                          submission->overflow_dispatch_count);
  }
  if (submission->fill_count) {
    IREE_HAL_METAL_JOURNAL_SUMMARY_APPEND("%s@fill*%u", length ? "," : "",
                                          submission->fill_count);
  }
  if (submission->copy_count) {
    IREE_HAL_METAL_JOURNAL_SUMMARY_APPEND("%s@copy*%u", length ? "," : "",
                                          submission->copy_count);
  }
  if (submission->update_count) {
    IREE_HAL_METAL_JOURNAL_SUMMARY_APPEND("%s@update*%u", length ? "," : "",
                                          submission->update_count);
  }
#undef IREE_HAL_METAL_JOURNAL_SUMMARY_APPEND
  return length;
}

iree_hal_metal_journal_ticket_t iree_hal_metal_journal_begin(
    iree_hal_metal_journal_t* journal) {
  (void)journal;
  iree_hal_metal_journal_ticket_t ticket = {
      .sequence =
          (uint64_t)iree_atomic_fetch_add(&iree_hal_metal_journal_next_sequence,
                                          1, iree_memory_order_relaxed) +
          1,
      .slot = -1,
      .commit_time = 0,
  };
  return ticket;
}

void iree_hal_metal_journal_format_label(
    const iree_hal_metal_journal_ticket_t* ticket,
    const iree_hal_metal_journal_submission_t* submission, char* buffer,
    iree_host_size_t capacity) {
  if (!capacity) {
    return;
  }
  const int prefix =
      iree_snprintf(buffer, capacity, "loom#%" PRIu64 " ", ticket->sequence);
  if (prefix < 0 || (iree_host_size_t)prefix >= capacity) {
    return;
  }
  iree_host_size_t length = (iree_host_size_t)prefix;
  length += iree_hal_metal_journal_format_summary(submission, buffer + length,
                                                  capacity - length);
  if (length == (iree_host_size_t)prefix) {
    iree_snprintf(buffer + length, capacity - length, "%s", submission->origin);
  }
}

static void iree_hal_metal_journal_format_grids(
    const iree_hal_metal_journal_submission_t* submission, char* buffer,
    iree_host_size_t capacity) {
  iree_host_size_t length = 0;
  buffer[0] = 0;
  for (iree_host_size_t i = 0;
       i < submission->grid_count && length + 1 < capacity; ++i) {
    const iree_hal_metal_journal_grid_t* grid = &submission->grids[i];
    int n = 0;
    if (grid->indirect) {
      n = iree_snprintf(buffer + length, capacity - length,
                        "%s%.*s:indirect/%ux%ux%u", i ? ";" : "",
                        (int)grid->name.size, grid->name.data,
                        grid->workgroup_size[0], grid->workgroup_size[1],
                        grid->workgroup_size[2]);
    } else {
      n = iree_snprintf(buffer + length, capacity - length,
                        "%s%.*s:%ux%ux%u/%ux%ux%u", i ? ";" : "",
                        (int)grid->name.size, grid->name.data,
                        grid->workgroup_count[0], grid->workgroup_count[1],
                        grid->workgroup_count[2], grid->workgroup_size[0],
                        grid->workgroup_size[1], grid->workgroup_size[2]);
    }
    if (n < 0) {
      break;
    }
    length = iree_min(length + (iree_host_size_t)n, capacity - 1);
  }
}

void iree_hal_metal_journal_record_commit(
    iree_hal_metal_journal_t* journal, iree_hal_metal_journal_ticket_t* ticket,
    const iree_hal_metal_journal_submission_t* submission) {
  char summary[IREE_HAL_METAL_JOURNAL_SUMMARY_LENGTH];
  iree_hal_metal_journal_format_summary(submission, summary, sizeof(summary));
  char grids[512];
  iree_hal_metal_journal_format_grids(submission, grids, sizeof(grids));

  ticket->commit_time = iree_time_now();
  ticket->slot = -1;
  if (journal->watchdog_threshold > 0) {
    iree_slim_mutex_lock(&journal->inflight_mutex);
    for (int32_t i = 0; i < IREE_HAL_METAL_JOURNAL_INFLIGHT_CAPACITY; ++i) {
      iree_hal_metal_journal_inflight_t* entry = &journal->inflight[i];
      if (entry->used) {
        continue;
      }
      entry->used = true;
      entry->sequence = ticket->sequence;
      entry->commit_time = ticket->commit_time;
      entry->next_report_time =
          ticket->commit_time + journal->watchdog_threshold;
      entry->report_count = 0;
      memcpy(entry->summary, summary, sizeof(entry->summary));
      ++journal->inflight_count;
      ticket->slot = i;
      break;
    }
    iree_slim_mutex_unlock(&journal->inflight_mutex);
    if (ticket->slot < 0) {
      iree_atomic_fetch_add(&journal->unwatched_count, 1,
                            iree_memory_order_relaxed);
    }
  }
  iree_atomic_fetch_add(&journal->commit_count, 1, iree_memory_order_relaxed);

  iree_hal_metal_journal_line_t line;
  iree_hal_metal_journal_line_begin(journal, "commit", &line);
  iree_hal_metal_journal_line_append_u64(&line, "seq", ticket->sequence);
  iree_hal_metal_journal_line_append_u64(&line, "queue",
                                         submission->queue_ordinal);
  iree_hal_metal_journal_line_append_u64(&line, "epoch", submission->epoch);
  iree_hal_metal_journal_line_append_cstring(&line, "origin",
                                             submission->origin);
  iree_hal_metal_journal_line_append_u64(&line, "dispatches",
                                         submission->dispatch_count);
  iree_hal_metal_journal_line_append_u64(&line, "fills",
                                         submission->fill_count);
  iree_hal_metal_journal_line_append_u64(&line, "copies",
                                         submission->copy_count);
  iree_hal_metal_journal_line_append_u64(&line, "updates",
                                         submission->update_count);
  iree_hal_metal_journal_line_append_u64(&line, "barriers",
                                         submission->barrier_count);
  iree_hal_metal_journal_line_append_u64(&line, "empty",
                                         submission->empty_dispatch_count);
  iree_hal_metal_journal_line_append_u64(&line, "indirect",
                                         submission->indirect_dispatch_count);
  iree_hal_metal_journal_line_append_u64(&line, "bound_bytes",
                                         submission->bound_bytes);
  iree_hal_metal_journal_line_append_u64(&line, "waits",
                                         submission->wait_count);
  iree_hal_metal_journal_line_append_u64(&line, "gpu_waits",
                                         submission->encoded_wait_count);
  iree_hal_metal_journal_line_append_u64(&line, "signals",
                                         submission->signal_count);
  iree_hal_metal_journal_line_append_i64(&line, "inflight",
                                         submission->inflight_count);
  iree_hal_metal_journal_line_append_u64(&line, "watched",
                                         ticket->slot >= 0 ? 1 : 0);
  iree_hal_metal_journal_line_append_cstring(&line, "kernels", summary);
  iree_hal_metal_journal_line_append_cstring(&line, "grids", grids);
  iree_hal_metal_journal_emit(journal, &line, IREE_HAL_METAL_JOURNAL_SYNC_NONE,
                              IREE_HAL_METAL_JOURNAL_SEVERITY_INFO);
#if defined(__APPLE__)
  if (journal->emit_os_log) {
    os_signpost_interval_begin(journal->signpost_log,
                               (os_signpost_id_t)ticket->sequence,
                               "command_buffer", "seq=%llu dev=%d %{public}s",
                               (unsigned long long)ticket->sequence,
                               (int)journal->device_ordinal, summary);
  }
#endif  // __APPLE__
}

void iree_hal_metal_journal_record_kernels(
    iree_hal_metal_journal_t* journal, uint64_t sequence,
    uint32_t dispatch_count, iree_host_size_t kernel_count,
    const iree_hal_metal_journal_kernel_count_t* kernels) {
  iree_host_size_t next = 0;
  uint32_t part = 0;
  do {
    iree_hal_metal_journal_line_t line;
    iree_hal_metal_journal_line_begin(journal, "kernels", &line);
    iree_hal_metal_journal_line_append_u64(&line, "seq", sequence);
    iree_hal_metal_journal_line_append_u64(&line, "part", part++);
    iree_hal_metal_journal_line_append_u64(&line, "dispatches", dispatch_count);
    iree_hal_metal_journal_line_append_u64(&line, "distinct", kernel_count);
    iree_hal_metal_journal_line_append(&line, " list=", 6);
    // Entries never split across records; 24 bytes covers "*count" and ",".
    bool first = true;
    while (next < kernel_count) {
      const iree_string_view_t name = kernels[next].name;
      if (line.length + name.size + 24 > iree_hal_metal_journal_line_capacity() &&
          !first) {
        break;
      }
      if (!first) {
        iree_hal_metal_journal_line_append_char(&line, ',');
      }
      iree_hal_metal_journal_line_append(&line, name.data, name.size);
      iree_hal_metal_journal_line_appendf(&line, "*%u", kernels[next].count);
      first = false;
      ++next;
    }
    iree_hal_metal_journal_emit(journal, &line, IREE_HAL_METAL_JOURNAL_SYNC_NONE,
                                IREE_HAL_METAL_JOURNAL_SEVERITY_INFO);
  } while (next < kernel_count);
}

void iree_hal_metal_journal_record_commit_slow(
    iree_hal_metal_journal_t* journal,
    const iree_hal_metal_journal_ticket_t* ticket, iree_duration_t duration) {
  iree_hal_metal_journal_line_t line;
  iree_hal_metal_journal_line_begin(journal, "commit_slow", &line);
  iree_hal_metal_journal_line_append_u64(&line, "seq", ticket->sequence);
  iree_hal_metal_journal_line_append_us(&line, "commit_us", duration);
  iree_hal_metal_journal_emit(journal, &line, IREE_HAL_METAL_JOURNAL_SYNC_NONE,
                              IREE_HAL_METAL_JOURNAL_SEVERITY_ERROR);
}

void iree_hal_metal_journal_record_abandon(
    iree_hal_metal_journal_t* journal,
    const iree_hal_metal_journal_ticket_t* ticket, iree_status_t status) {
  iree_hal_metal_journal_line_t line;
  iree_hal_metal_journal_line_begin(journal, "abandon", &line);
  iree_hal_metal_journal_line_append_u64(&line, "seq", ticket->sequence);
  iree_hal_metal_journal_line_append_cstring(
      &line, "status", iree_status_code_string(iree_status_code(status)));
  // The message names the failing export or binding; records truncate at
  // IREE_HAL_METAL_JOURNAL_MAX_RECORD_LENGTH.
  char message[512];
  iree_host_size_t message_length = 0;
  if (!iree_status_format(status, sizeof(message), message, &message_length)) {
    message_length = 0;
  }
  message_length = iree_min(message_length, sizeof(message) - 1);
  iree_hal_metal_journal_line_append_string(
      &line, "error", iree_make_string_view(message, message_length));
  iree_hal_metal_journal_emit(journal, &line, IREE_HAL_METAL_JOURNAL_SYNC_NONE,
                              IREE_HAL_METAL_JOURNAL_SEVERITY_ERROR);
}

// Appends |seconds| with microsecond precision.
static void iree_hal_metal_journal_line_append_seconds(
    iree_hal_metal_journal_line_t* line, const char* key, double seconds) {
  iree_hal_metal_journal_line_appendf(line, " %s=%.6f", key, seconds);
}

void iree_hal_metal_journal_record_complete(
    iree_hal_metal_journal_t* journal,
    const iree_hal_metal_journal_ticket_t* ticket,
    const iree_hal_metal_journal_completion_t* completion) {
  const iree_time_t now = iree_time_now();
  char summary[IREE_HAL_METAL_JOURNAL_SUMMARY_LENGTH];
  summary[0] = 0;
  uint32_t report_count = 0;
  if (ticket->slot >= 0) {
    iree_slim_mutex_lock(&journal->inflight_mutex);
    iree_hal_metal_journal_inflight_t* entry = &journal->inflight[ticket->slot];
    if (entry->used && entry->sequence == ticket->sequence) {
      memcpy(summary, entry->summary, sizeof(summary));
      report_count = entry->report_count;
      entry->used = false;
      --journal->inflight_count;
    }
    iree_slim_mutex_unlock(&journal->inflight_mutex);
  }
  const bool failed = completion->error_domain != NULL ||
                      completion->status_code != IREE_STATUS_OK;
  iree_atomic_fetch_add(&journal->complete_count, 1, iree_memory_order_relaxed);
  if (failed) {
    iree_atomic_fetch_add(&journal->error_count, 1, iree_memory_order_relaxed);
  }

  iree_hal_metal_journal_line_t line;
  iree_hal_metal_journal_line_begin(journal, "complete", &line);
  iree_hal_metal_journal_line_append_u64(&line, "seq", ticket->sequence);
  iree_hal_metal_journal_line_append_cstring(&line, "status",
                                             completion->status);
  iree_hal_metal_journal_line_append_cstring(
      &line, "hal_status", iree_status_code_string(completion->status_code));
  iree_hal_metal_journal_line_append_us(&line, "latency_us",
                                        now - ticket->commit_time);
  if (completion->gpu_end_seconds > 0.0) {
    iree_hal_metal_journal_line_append_seconds(&line, "gpu_start_s",
                                               completion->gpu_start_seconds);
    iree_hal_metal_journal_line_append_seconds(&line, "gpu_end_s",
                                               completion->gpu_end_seconds);
    iree_hal_metal_journal_line_append_i64(
        &line, "gpu_us",
        (int64_t)llround(
            (completion->gpu_end_seconds - completion->gpu_start_seconds) *
            1e6));
  }
  if (completion->kernel_end_seconds > 0.0) {
    iree_hal_metal_journal_line_append_i64(
        &line, "kernel_us",
        (int64_t)llround((completion->kernel_end_seconds -
                          completion->kernel_start_seconds) *
                         1e6));
  }
  iree_hal_metal_journal_line_append_seconds(
      &line, "host_s",
      iree_hal_metal_journal_mach_seconds(iree_hal_metal_journal_mach_now()));
  if (report_count) {
    iree_hal_metal_journal_line_append_u64(&line, "watchdog_reports",
                                           report_count);
  }
  if (summary[0]) {
    iree_hal_metal_journal_line_append_cstring(&line, "kernels", summary);
  }
  if (completion->error_domain) {
    iree_hal_metal_journal_line_append_cstring(&line, "error_domain",
                                               completion->error_domain);
    iree_hal_metal_journal_line_append_i64(&line, "error_code",
                                           completion->error_code);
    iree_hal_metal_journal_line_append_cstring(&line, "error",
                                               completion->error_description);
  }
  if (completion->encoder_states) {
    iree_hal_metal_journal_line_append_cstring(&line, "encoders",
                                               completion->encoder_states);
  }
  iree_hal_metal_journal_emit(journal, &line,
                              failed ? IREE_HAL_METAL_JOURNAL_SYNC_FULL
                                     : IREE_HAL_METAL_JOURNAL_SYNC_NONE,
                              failed ? IREE_HAL_METAL_JOURNAL_SEVERITY_ERROR
                                     : IREE_HAL_METAL_JOURNAL_SEVERITY_INFO);
#if defined(__APPLE__)
  if (journal->emit_os_log) {
    os_signpost_interval_end(journal->signpost_log,
                             (os_signpost_id_t)ticket->sequence,
                             "command_buffer", "seq=%llu status=%{public}s",
                             (unsigned long long)ticket->sequence,
                             completion->status ? completion->status : "");
  }
#endif  // __APPLE__
}

//===----------------------------------------------------------------------===//
// Queue blocking points
//===----------------------------------------------------------------------===//

void iree_hal_metal_journal_record_defer(iree_hal_metal_journal_t* journal,
                                         uint64_t epoch, const char* operation,
                                         const char* reason,
                                         uint32_t wait_count) {
  iree_hal_metal_journal_line_t line;
  iree_hal_metal_journal_line_begin(journal, "defer", &line);
  iree_hal_metal_journal_line_append_u64(&line, "epoch", epoch);
  iree_hal_metal_journal_line_append_cstring(&line, "op", operation);
  iree_hal_metal_journal_line_append_cstring(&line, "reason", reason);
  iree_hal_metal_journal_line_append_u64(&line, "waits", wait_count);
  iree_hal_metal_journal_emit(journal, &line, IREE_HAL_METAL_JOURNAL_SYNC_NONE,
                              IREE_HAL_METAL_JOURNAL_SEVERITY_INFO);
}

void iree_hal_metal_journal_record_resume(iree_hal_metal_journal_t* journal,
                                          uint64_t epoch,
                                          iree_duration_t waited,
                                          iree_status_code_t status_code) {
  iree_hal_metal_journal_line_t line;
  iree_hal_metal_journal_line_begin(journal, "resume", &line);
  iree_hal_metal_journal_line_append_u64(&line, "epoch", epoch);
  iree_hal_metal_journal_line_append_us(&line, "waited_us", waited);
  iree_hal_metal_journal_line_append_cstring(
      &line, "status", iree_status_code_string(status_code));
  iree_hal_metal_journal_emit(journal, &line, IREE_HAL_METAL_JOURNAL_SYNC_NONE,
                              IREE_HAL_METAL_JOURNAL_SEVERITY_INFO);
}

void iree_hal_metal_journal_record_drain_begin(
    iree_hal_metal_journal_t* journal, int32_t inflight_count) {
  iree_hal_metal_journal_line_t line;
  iree_hal_metal_journal_line_begin(journal, "drain_begin", &line);
  iree_hal_metal_journal_line_append_i64(&line, "inflight", inflight_count);
  iree_hal_metal_journal_emit(journal, &line, IREE_HAL_METAL_JOURNAL_SYNC_NONE,
                              IREE_HAL_METAL_JOURNAL_SEVERITY_INFO);
}

void iree_hal_metal_journal_record_drain_end(iree_hal_metal_journal_t* journal,
                                             iree_duration_t waited) {
  iree_hal_metal_journal_line_t line;
  iree_hal_metal_journal_line_begin(journal, "drain_end", &line);
  iree_hal_metal_journal_line_append_us(&line, "waited_us", waited);
  iree_hal_metal_journal_emit(journal, &line, IREE_HAL_METAL_JOURNAL_SYNC_NONE,
                              IREE_HAL_METAL_JOURNAL_SEVERITY_INFO);
}

//===----------------------------------------------------------------------===//
// Watchdog
//===----------------------------------------------------------------------===//

// Reports gathered under the lock and written after it is released, so
// completion handlers never wait on journal I/O.
#define IREE_HAL_METAL_JOURNAL_REPORT_BATCH 8

typedef struct iree_hal_metal_journal_report_t {
  uint64_t sequence;
  iree_duration_t age;
  uint32_t report_count;
  char summary[IREE_HAL_METAL_JOURNAL_SUMMARY_LENGTH];
} iree_hal_metal_journal_report_t;

iree_host_size_t iree_hal_metal_journal_check_inflight(
    iree_hal_metal_journal_t* journal, iree_time_t now) {
  if (journal->watchdog_threshold <= 0) {
    return 0;
  }
  iree_host_size_t total = 0;
  for (;;) {
    iree_hal_metal_journal_report_t
        reports[IREE_HAL_METAL_JOURNAL_REPORT_BATCH];
    iree_host_size_t report_count = 0;
    int32_t inflight_count = 0;
    iree_slim_mutex_lock(&journal->inflight_mutex);
    inflight_count = journal->inflight_count;
    for (int32_t i = 0; i < IREE_HAL_METAL_JOURNAL_INFLIGHT_CAPACITY &&
                        report_count < IREE_HAL_METAL_JOURNAL_REPORT_BATCH;
         ++i) {
      iree_hal_metal_journal_inflight_t* entry = &journal->inflight[i];
      if (!entry->used || now < entry->next_report_time) {
        continue;
      }
      ++entry->report_count;
      entry->next_report_time =
          journal->watchdog_repeat == IREE_DURATION_INFINITE
              ? IREE_TIME_INFINITE_FUTURE
              : now + journal->watchdog_repeat;
      iree_hal_metal_journal_report_t* report = &reports[report_count++];
      report->sequence = entry->sequence;
      report->age = now - entry->commit_time;
      report->report_count = entry->report_count;
      memcpy(report->summary, entry->summary, sizeof(report->summary));
    }
    iree_slim_mutex_unlock(&journal->inflight_mutex);
    for (iree_host_size_t i = 0; i < report_count; ++i) {
      iree_hal_metal_journal_line_t line;
      iree_hal_metal_journal_line_begin(journal, "watchdog", &line);
      iree_hal_metal_journal_line_append_cstring(&line, "level", "WARNING");
      iree_hal_metal_journal_line_append_u64(&line, "seq", reports[i].sequence);
      iree_hal_metal_journal_line_append_i64(&line, "age_ms",
                                             reports[i].age / 1000000);
      iree_hal_metal_journal_line_append_u64(&line, "report",
                                             reports[i].report_count);
      iree_hal_metal_journal_line_append_i64(&line, "inflight", inflight_count);
      iree_hal_metal_journal_line_append_cstring(&line, "kernels",
                                                 reports[i].summary);
      iree_hal_metal_journal_emit(journal, &line,
                                  IREE_HAL_METAL_JOURNAL_SYNC_FULL,
                                  IREE_HAL_METAL_JOURNAL_SEVERITY_ERROR);
    }
    total += report_count;
    if (report_count < IREE_HAL_METAL_JOURNAL_REPORT_BATCH) {
      return total;
    }
  }
}
