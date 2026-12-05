#!/bin/bash
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# Validates Metal dispatch profiling on a real device. THIS RUNS GPU WORK.
#
# Usage:
#   validate_metal_profile.sh <cmake-build-dir> [-- <workload command...>]
#
# 1. Runs the profiling cases of the CTS metallib dispatch test (wave timing,
#    command stages, fence ordering, spec flags, device record frequency).
# 2. With a workload command after "--" (for example loom-run on a model with
#    --device=metal), runs it with LOOM_METAL_JOURNAL and appends
#    --device_profiling_mode=dispatch-events and --device_profiling_output, then
#    checks with metal_profile_waves.py that the sum of the timed waves of
#    every joined command buffer (at least JOURNAL_MIN_US long) is within
#    TOLERANCE (default 0.10) of that command buffer's GPU time from the
#    journal. The workload must accept the device_profiling flags.
#
# Set GPU_RUN to a wrapper that serializes GPU jobs (it receives the command
# as its arguments); without it the workloads run directly.

set -euo pipefail

if [[ $# -lt 1 ]]; then
  sed -n '9,24p' "$0"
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
READER=(python3 -I "$SCRIPT_DIR/metal_profile_waves.py")
IREE_PROFILE="$BUILD_DIR/runtime/src/iree/tools/iree-profile/iree-profile"
CTS="$BUILD_DIR/runtime/src/iree/hal/driver/metal/cts/metallib_dispatch_tests"
TOLERANCE=${TOLERANCE:-0.10}
JOURNAL_MIN_US=${JOURNAL_MIN_US:-200}
OUT_DIR=$(mktemp -d "${TMPDIR:-/tmp}/metal-profile-validate.XXXXXX")
WRAP=()
if [[ -n "${GPU_RUN:-}" ]]; then
  WRAP=("$GPU_RUN")
else
  echo "note: GPU_RUN is unset; running GPU workloads without a lock" >&2
fi
FAILED=0

echo "==== [cts] metallib_dispatch_tests profiling cases"
if ! ${WRAP[@]+"${WRAP[@]}"} "$CTS" --gtest_filter='*DispatchProfiling*'; then
  echo "FAIL [cts] profiling cases failed"
  FAILED=1
fi
echo "==== [cts] metallib_dispatch_tests full suite (profiling must not leak)"
if ! ${WRAP[@]+"${WRAP[@]}"} "$CTS"; then
  echo "FAIL [cts] suite failed"
  FAILED=1
fi

if [[ ${#WORKLOAD[@]} -gt 0 ]]; then
  BUNDLE="$OUT_DIR/workload.irpf"
  mkdir -p "$OUT_DIR/journal"
  echo "==== [workload] ${WORKLOAD[*]}"
  if ! LOOM_METAL_JOURNAL="$OUT_DIR/journal/journal.%p.log" \
      ${WRAP[@]+"${WRAP[@]}"} "${WORKLOAD[@]}" \
      --device_profiling_mode=dispatch-events \
      --device_profiling_output="$BUNDLE"; then
    echo "FAIL [workload] command failed"
    FAILED=1
  elif [[ ! -s "$BUNDLE" ]]; then
    echo "FAIL [workload] no profile bundle was written"
    FAILED=1
  else
    echo "---- [workload] iree-profile summary"
    "$IREE_PROFILE" summary "$BUNDLE" || FAILED=1
    echo "---- [workload] command buffer shapes"
    "${READER[@]}" "$BUNDLE" --iree-profile "$IREE_PROFILE" --list || FAILED=1
    echo "---- [workload] waves against journal GPU time"
    if ! "${READER[@]}" "$BUNDLE" --iree-profile "$IREE_PROFILE" \
        --min-submissions 1 --journal "$OUT_DIR"/journal/journal.*.log \
        --journal-min-us "$JOURNAL_MIN_US" --check-journal "$TOLERANCE"; then
      FAILED=1
    fi
  fi
fi

echo "outputs kept in $OUT_DIR"
if [[ $FAILED -ne 0 ]]; then
  echo "RESULT: FAIL"
  exit 1
fi
echo "RESULT: PASS"
