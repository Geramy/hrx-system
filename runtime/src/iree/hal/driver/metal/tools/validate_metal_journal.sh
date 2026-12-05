#!/bin/bash
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# Validates the Metal submission journal on a real device. THIS RUNS GPU WORK.
#
# Usage:
#   validate_metal_journal.sh <cmake-build-dir> [-- <workload command...>]
#
# Runs the smallest Metal workload in the tree (the CTS metallib dispatch test,
# whose only kernel is copy_i32) twice with LOOM_METAL_JOURNAL set:
#   1. LOOM_METAL_JOURNAL_SYNC=full and LOOM_METAL_JOURNAL_DEBUG_GROUPS=1,
#   2. default journal settings,
# and checks each journal: device and executable records, one successful
# completion with GPU times per commit, nothing unretired, no watchdog report,
# and the os_log mirror visible to `log show`. An optional workload command
# after "--" (for example a loom-serve request) runs third with the journal
# enabled and gets the same structural check without kernel expectations.
#
# Set GPU_RUN to a wrapper that serializes GPU jobs (it receives the command
# as its arguments); without it the workloads run directly.

set -euo pipefail

if [[ $# -lt 1 ]]; then
  sed -n '9,25p' "$0"
  exit 2
fi
BUILD_DIR=$(cd "$1" && pwd)
shift
WORKLOAD=()
if [[ $# -gt 0 ]]; then
  [[ "$1" == "--" ]] && shift
  WORKLOAD=("$@")
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
CHECK=(python3 -I "$SCRIPT_DIR/metal_journal_check.py")
OUT_DIR=$(mktemp -d "${TMPDIR:-/tmp}/metal-journal-validate.XXXXXX")
WRAP=()
if [[ -n "${GPU_RUN:-}" ]]; then
  WRAP=("$GPU_RUN")
else
  echo "note: GPU_RUN is unset; running GPU workloads without a lock" >&2
fi
START_TIME=$(date '+%Y-%m-%d %H:%M:%S')
FAILED=0

# Checks and reports one journal directory; records failure without exiting so
# every phase reports.
check_phase() {
  local name=$1
  shift
  local journals=("$OUT_DIR/$name"/journal.*.log)
  if [[ ! -e "${journals[0]}" ]]; then
    echo "FAIL [$name] no journal was written"
    FAILED=1
    return
  fi
  echo "---- [$name] report"
  "${CHECK[@]}" report "${journals[@]}" || true
  echo "---- [$name] check"
  if ! "${CHECK[@]}" check "${journals[@]}" "$@"; then
    FAILED=1
  fi
}

run_ctest_phase() {
  local name=$1
  shift
  mkdir -p "$OUT_DIR/$name"
  echo "==== [$name] metallib_dispatch_tests with $*"
  if ! env "$@" LOOM_METAL_JOURNAL="$OUT_DIR/$name/journal.%p.log" \
      ${WRAP[@]+"${WRAP[@]}"} ctest --test-dir "$BUILD_DIR" --output-on-failure \
      -R '^iree/hal/driver/metal/cts/metallib_dispatch_tests$'; then
    echo "FAIL [$name] workload failed"
    FAILED=1
  fi
}

run_ctest_phase sync_debug LOOM_METAL_JOURNAL_SYNC=full LOOM_METAL_JOURNAL_DEBUG_GROUPS=1
check_phase sync_debug --expect-kernel copy_i32 --expect-debug-groups \
  --expect-abandon INVALID_ARGUMENT
if ! grep -h ' ev=device_create ' "$OUT_DIR"/sync_debug/journal.*.log | grep -q ' sync=full '; then
  echo "FAIL [sync_debug] device_create does not report sync=full"
  FAILED=1
fi

run_ctest_phase defaults LOOM_METAL_JOURNAL_OSLOG=1
check_phase defaults --expect-kernel copy_i32 --expect-abandon INVALID_ARGUMENT

if [[ ${#WORKLOAD[@]} -gt 0 ]]; then
  mkdir -p "$OUT_DIR/workload"
  echo "==== [workload] ${WORKLOAD[*]}"
  if ! LOOM_METAL_JOURNAL="$OUT_DIR/workload/journal.%p.log" ${WRAP[@]+"${WRAP[@]}"} "${WORKLOAD[@]}"; then
    echo "FAIL [workload] command failed"
    FAILED=1
  fi
  check_phase workload
fi

echo "==== os_log mirror (subsystem dev.loom.metal since $START_TIME)"
OSLOG_COMMITS=$(log show --style compact --start "$START_TIME" \
    --predicate 'subsystem == "dev.loom.metal"' 2>/dev/null | grep -c ' ev=commit ' || true)
echo "os_log commit records: $OSLOG_COMMITS"
if [[ "$OSLOG_COMMITS" -lt 1 ]]; then
  echo "FAIL os_log mirror has no commit records"
  FAILED=1
fi

echo "journals kept in $OUT_DIR"
if [[ $FAILED -ne 0 ]]; then
  echo "RESULT: FAIL"
  exit 1
fi
echo "RESULT: PASS"
