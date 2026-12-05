#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Host test for metal_profile_waves.py on synthetic iree-profile rows."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "metal_profile_waves.py")


def dispatch_row(submission, command_index, start, end, key):
    return {
        "type": "dispatch_event", "session_id": 1, "submission_id": submission,
        "command_buffer_id": 9, "command_index": command_index, "key": key,
        "start_tick": start, "end_tick": end, "duration_ticks": end - start,
        "valid": True, "duration_scale_available": True,
        "duration_ns": (end - start) * 2,
    }


def operation_row(command_index, op, key):
    return {
        "type": "command_operation", "session_id": 1, "command_buffer_id": 9,
        "command_index": command_index, "op": op, "key": key,
    }


# Command buffer 9: [0 rms, 1 qkv] barrier(2) [3 attn] barrier(4) [5 fill,
# 6 down]. Wave starts are command indices 0, 3 and 5.
OPERATIONS = [
    operation_row(0, "dispatch", "rms_norm"),
    operation_row(1, "dispatch", "qkv_matmul"),
    operation_row(2, "barrier", ""),
    operation_row(3, "dispatch", "attention"),
    operation_row(4, "barrier", ""),
    operation_row(5, "fill", ""),
    operation_row(6, "dispatch", "down_proj"),
]


def submission_rows(submission, base):
    # Ticks are 2 ns; waves take 100, 400 and 50 ticks with 10-tick gaps.
    return [
        dispatch_row(submission, 0, base, base + 100, "rms_norm"),
        dispatch_row(submission, 3, base + 110, base + 510, "attention"),
        dispatch_row(submission, 5, base + 520, base + 570, "down_proj"),
    ]


def journal_line(fields):
    body = " ".join(f"{k}={v}" for k, v in fields.items())
    return f"loom.metal.v1 ts=0 mono_ns=0 pid=1 dev=0 {body}\n"


class MetalProfileWavesTest(unittest.TestCase):

    def run_script(self, rows, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "rows.jsonl")
            with open(path, "w") as file:
                for row in rows:
                    file.write(json.dumps(row) + "\n")
            journal = os.path.join(tmp, "journal.1.log")
            with open(journal, "w") as file:
                for epoch, gpu_us in ((10, 1), (11, 1), (12, 5)):
                    file.write(journal_line(
                        {"ev": "commit", "seq": epoch, "epoch": epoch}))
                    file.write(journal_line(
                        {"ev": "complete", "seq": epoch, "gpu_us": gpu_us}))
            argv = [sys.executable, "-I", SCRIPT, path, *extra]
            argv = [a.replace("@JOURNAL", journal) for a in argv]
            return subprocess.run(argv, capture_output=True, text=True)

    def test_ranks_waves_with_kernels(self):
        rows = OPERATIONS + submission_rows(10, 1000) + submission_rows(11, 5000)
        result = self.run_script(rows, "--check-coverage", "0.9")
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        lines = result.stdout.splitlines()
        self.assertIn("2 profiled command buffer submissions", lines[0])
        table = [l for l in lines
                 if l.startswith("   ") and l.split()[0].isdigit()]
        # The attention wave (400 ticks = 0.8 us) ranks first.
        self.assertTrue(table[0].split()[0] == "1", result.stdout)
        self.assertIn("attention", table[0])
        self.assertIn("0.80", table[0])
        # Wave 0 names both kernels between the first two barriers.
        wave0 = [l for l in table if l.split()[0] == "0"][0]
        self.assertIn("rms_norm, qkv_matmul", wave0)
        # 550 timed ticks of a 570-tick span.
        self.assertIn("96.5% of the span", result.stdout)
        self.assertIn("coverage check", result.stdout)

    def test_journal_join(self):
        rows = OPERATIONS + submission_rows(12, 1000)
        result = self.run_script(
            rows, "--min-submissions", "1", "--journal", "@JOURNAL",
            "--journal-min-us", "0", "--check-journal", "0.10")
        # 550 ticks * 2 ns = 1.1 us of waves against 5 us of GPU time.
        self.assertEqual(1, result.returncode, result.stdout + result.stderr)
        self.assertIn("1 joined", result.stdout)
        self.assertIn("median 0.220", result.stdout)
        self.assertIn("FAIL", result.stdout)

    def small_command_buffer(self, submission):
        # Command buffer 8 holds one dispatch and no barriers.
        return [
            {**operation_row(0, "dispatch", "sample"), "command_buffer_id": 8},
            {**dispatch_row(submission, 0, 9000, 9030, "sample"),
             "command_buffer_id": 8},
        ]

    def test_filters_by_dispatch_count(self):
        rows = (OPERATIONS + submission_rows(10, 1000) + submission_rows(11, 5000)
                + self.small_command_buffer(20) + self.small_command_buffer(21))
        listed = self.run_script(rows, "--list")
        self.assertEqual(0, listed.returncode, listed.stderr)
        shapes = [l.split() for l in listed.stdout.splitlines()[1:]]
        self.assertEqual([["4", "3", "2"], ["1", "1", "2"]],
                         [shape[:3] for shape in shapes])

        result = self.run_script(rows, "--dispatches", "1")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("2 profiled command buffer submissions", result.stdout)
        self.assertIn("1 waves, 1 dispatches", result.stdout)
        self.assertNotIn("attention", result.stdout)

        result = self.run_script(rows, "--dispatches", "2-6")
        self.assertIn("3 waves, 4 dispatches", result.stdout)
        self.assertNotIn("sample", result.stdout)

        result = self.run_script(rows, "--dispatches", "839")
        self.assertNotEqual(0, result.returncode)
        self.assertIn("see --list", result.stderr)

    def test_by_kernel_table(self):
        rows = OPERATIONS + submission_rows(10, 1000) + submission_rows(11, 5000)
        result = self.run_script(rows)
        lines = result.stdout.splitlines()
        start = next(i for i, l in enumerate(lines) if "by kernel" in l)
        first = lines[start + 2].split()
        # One attention stage per submission at 0.80 us, 72.7% of stage time.
        self.assertEqual(["1.0", "0.80", "72.7%", "attention"], first)
        self.assertIn("rms_norm, qkv_matmul", lines[start + 3])

    def test_missing_rows_is_an_error(self):
        result = self.run_script(OPERATIONS)
        self.assertNotEqual(0, result.returncode)
        self.assertIn("no dispatch_event rows", result.stderr)


if __name__ == "__main__":
    unittest.main()
