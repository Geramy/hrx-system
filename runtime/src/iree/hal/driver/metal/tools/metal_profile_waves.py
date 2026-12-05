#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Ranks barrier-separated waves of Metal command buffers by GPU time.

The Metal HAL device, profiling with DISPATCH_EVENTS, times each stage of a
command buffer: with the default LOOM_METAL_PROFILE_STAGE=barrier a stage is a
wave (the commands between two barriers); with LOOM_METAL_PROFILE_STAGE=command
it is one command. Each timed stage becomes one dispatch event whose
command_index is the first command of the stage, so stage k covers command
indices [index_k, index_k+1) of its submission. The command buffer's
COMMAND_OPERATIONS records say which kernels those indices are.

Input is an .irpf bundle (iree-profile is run on it) or the JSONL output of
  iree-profile dispatch --format=jsonl --dispatch_events FILE
  iree-profile command --format=jsonl FILE
concatenated in any order.

Submissions are grouped by their wave signature (the kernels of every wave, in
order). Repeated signatures are steady-state work such as decode steps; the
report ranks the waves of the largest groups by mean GPU time and states how
much of each submission's GPU span the timed waves cover.

Usage:
  metal_profile_waves.py decode.irpf --iree-profile build/tools/iree-profile
  metal_profile_waves.py rows.jsonl --top 30 --min-submissions 8
  metal_profile_waves.py decode.irpf --iree-profile ... --list
  metal_profile_waves.py decode.irpf --iree-profile ... --dispatches 839
  metal_profile_waves.py decode.irpf --iree-profile ... --check-coverage 0.9
  metal_profile_waves.py decode.irpf --iree-profile ... \\
      --journal journal.*.log --check-journal 0.10

--journal joins each submission (a dispatch event's submission_id is the queue
epoch) with the LOOM_METAL_JOURNAL commit of the same epoch and compares the
sum of wave times with the command buffer's GPUStartTime..GPUEndTime.
"""

import argparse
import importlib.util
import json
import os
import statistics
import subprocess
import sys
from collections import defaultdict


def read_jsonl_lines(lines, dispatch_rows, operation_rows):
    for line_number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise SystemExit(f"line {line_number}: {error}")
        kind = row.get("type")
        if kind == "dispatch_event":
            dispatch_rows.append(row)
        elif kind == "command_operation":
            operation_rows.append(row)


def run_iree_profile(tool, bundle, command, extra):
    argv = [tool, command, "--format=jsonl", *extra, bundle]
    result = subprocess.run(argv, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        raise SystemExit(f"{' '.join(argv)} exited {result.returncode}")
    return result.stdout.splitlines()


def load(args):
    dispatch_rows = []
    operation_rows = []
    for path in args.inputs:
        if path.endswith(".irpf"):
            if not args.iree_profile:
                raise SystemExit(f"{path}: .irpf input needs --iree-profile")
            read_jsonl_lines(
                run_iree_profile(
                    args.iree_profile, path, "dispatch", ["--dispatch_events"]
                ),
                dispatch_rows,
                operation_rows,
            )
            read_jsonl_lines(
                run_iree_profile(args.iree_profile, path, "command", []),
                dispatch_rows,
                operation_rows,
            )
        else:
            with open(path, encoding="utf-8") as file:
                read_jsonl_lines(file, dispatch_rows, operation_rows)
    return dispatch_rows, operation_rows


def ns_per_tick(rows):
    """Derives the tick period from rows iree-profile already scaled."""
    ratios = [
        row["duration_ns"] / row["duration_ticks"]
        for row in rows
        if row.get("valid")
        and row.get("duration_scale_available")
        and row.get("duration_ticks", 0) > 0
        and row.get("duration_ns", 0) > 0
    ]
    if not ratios:
        return None
    return statistics.median(ratios)


class Wave:
    __slots__ = ("command_index", "end_index", "start", "end", "kernels")

    def __init__(self, row):
        self.command_index = row["command_index"]
        self.end_index = None
        self.start = row["start_tick"]
        self.end = row["end_tick"]
        self.kernels = []


def build_submissions(dispatch_rows, operation_rows):
    operations = defaultdict(dict)
    for row in operation_rows:
        operations[(row["session_id"], row["command_buffer_id"])][
            row["command_index"]
        ] = row

    grouped = defaultdict(list)
    for row in dispatch_rows:
        if not row.get("valid"):
            continue
        if row["command_buffer_id"] == 0:
            continue  # direct queue operations have no waves
        key = (row["session_id"], row["submission_id"], row["command_buffer_id"])
        grouped[key].append(row)

    submissions = []
    for (session_id, submission_id, command_buffer_id), rows in grouped.items():
        rows.sort(key=lambda row: row["command_index"])
        ops = operations.get((session_id, command_buffer_id), {})
        last_index = max(ops) + 1 if ops else rows[-1]["command_index"] + 1
        waves = [Wave(row) for row in rows]
        for i, wave in enumerate(waves):
            wave.end_index = (
                waves[i + 1].command_index if i + 1 < len(waves) else last_index
            )
            for index in range(wave.command_index, wave.end_index):
                op = ops.get(index)
                if op is not None and op["op"] == "dispatch":
                    wave.kernels.append(op["key"])
            if not wave.kernels:
                fallback = next(
                    row["key"] for row in rows
                    if row["command_index"] == wave.command_index
                )
                wave.kernels.append(fallback)
        dispatch_count = (
            sum(1 for op in ops.values() if op["op"] == "dispatch")
            if ops
            else sum(len(wave.kernels) for wave in waves)
        )
        submissions.append(
            {
                "session_id": session_id,
                "submission_id": submission_id,
                "command_buffer_id": command_buffer_id,
                "has_operations": bool(ops),
                "dispatch_count": dispatch_count,
                "waves": waves,
            }
        )
    submissions.sort(key=lambda s: (s["session_id"], s["submission_id"]))
    return submissions


def parse_count_ranges(text):
    """Parses "839", "800-900" or comma-separated lists of either."""
    ranges = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        low, _, high = part.partition("-")
        try:
            ranges.append((int(low), int(high) if high else int(low)))
        except ValueError:
            raise SystemExit(f"--dispatches: cannot parse {part!r}")
    return ranges


def filter_dispatch_count(submissions, ranges):
    return [
        s for s in submissions
        if any(low <= s["dispatch_count"] <= high for low, high in ranges)
    ]


def list_shapes(submissions, scale):
    unit = "us" if scale else "ticks"
    factor = scale / 1000.0 if scale else 1.0
    shapes = defaultdict(list)
    for submission in submissions:
        shapes[(submission["dispatch_count"], len(submission["waves"]))].append(
            coverage(submission)[1] * factor
        )
    print(f"{'dispatches':>10} {'waves':>6} {'submissions':>11} "
          f"{'span p50':>10} {'span total':>11}  ({unit})")
    for (dispatches, waves), spans in sorted(
        shapes.items(), key=lambda item: -sum(item[1])
    ):
        print(f"{dispatches:>10} {waves:>6} {len(spans):>11} "
              f"{statistics.median(spans):>10.1f} {sum(spans):>11.1f}")


def signature(submission):
    return tuple(tuple(wave.kernels) for wave in submission["waves"])


def coverage(submission):
    waves = submission["waves"]
    span = max(w.end for w in waves) - min(w.start for w in waves)
    busy = sum(w.end - w.start for w in waves)
    return busy, span


def describe_kernels(kernels, width):
    counts = defaultdict(int)
    order = []
    for kernel in kernels:
        if kernel not in counts:
            order.append(kernel)
        counts[kernel] += 1
    parts = [k if counts[k] == 1 else f"{k} x{counts[k]}" for k in order]
    text = ", ".join(parts)
    return text if len(text) <= width else text[: width - 3] + "..."


def print_by_kernel(args, members, factor, unit):
    """Aggregates stage time by the kernels a stage holds.

    A stage holding one kernel is that kernel's time; with the default
    barrier stages, concurrent kernels share a stage and are listed together.
    LOOM_METAL_PROFILE_STAGE=command makes every stage a single kernel.
    """
    totals = defaultdict(float)
    counts = defaultdict(int)
    for submission in members:
        for wave in submission["waves"]:
            name = describe_kernels(wave.kernels, args.width)
            totals[name] += (wave.end - wave.start) * factor
            counts[name] += 1
    grand = sum(totals.values())
    per_submission = len(members)
    print(f"   by kernel: per-submission {unit} (stages holding several "
          f"kernels are shared)")
    print(f"   {'stages':>7} {'time':>9} {'share':>6}  kernels")
    for name, total in sorted(totals.items(), key=lambda i: -i[1])[: args.top]:
        print(f"   {counts[name] / per_submission:>7.1f} "
              f"{total / per_submission:>9.2f} "
              f"{100 * total / grand if grand else 0:>5.1f}%  {name}")


def report(args, submissions, scale):
    unit = "us" if scale else "ticks"
    factor = scale / 1000.0 if scale else 1.0
    groups = defaultdict(list)
    for submission in submissions:
        groups[signature(submission)].append(submission)
    ranked = sorted(
        groups.items(),
        key=lambda item: -sum(coverage(s)[1] for s in item[1]),
    )
    print(
        f"{len(submissions)} profiled command buffer submissions, "
        f"{len(groups)} distinct wave signatures; times in {unit}"
        + ("" if scale else " (no tick scale in the bundle)")
    )
    if any(not s["has_operations"] for s in submissions):
        print(
            "note: some command buffers have no COMMAND_OPERATIONS records; "
            "their waves are named by the first kernel only"
        )
    worst_coverage = 1.0
    shown = 0
    for sig, members in ranked:
        if len(members) < args.min_submissions:
            continue
        if shown >= args.groups:
            break
        shown += 1
        spans = [coverage(s)[1] * factor for s in members]
        busies = [coverage(s)[0] * factor for s in members]
        group_coverage = sum(busies) / sum(spans) if sum(spans) else 1.0
        worst_coverage = min(worst_coverage, group_coverage)
        print()
        print(
            f"== signature {shown}: {len(members)} submissions, "
            f"{len(sig)} waves, {members[0]['dispatch_count']} dispatches, "
            f"command buffer ids {sorted({s['command_buffer_id'] for s in members})[:4]}"
        )
        print(
            f"   GPU span median {statistics.median(spans):.1f} {unit}, "
            f"timed waves median {statistics.median(busies):.1f} {unit}, "
            f"waves cover {100.0 * group_coverage:.1f}% of the span "
            f"(the rest is encoder and fence gaps between stages)"
        )
        per_wave = defaultdict(list)
        for submission in members:
            for position, wave in enumerate(submission["waves"]):
                per_wave[position].append((wave.end - wave.start) * factor)
        total = sum(sum(v) for v in per_wave.values())
        rows = sorted(per_wave.items(), key=lambda item: -sum(item[1]))
        print(
            f"   {'wave':>5} {'cmd':>6} {'mean':>9} {'p50':>9} {'max':>9} "
            f"{'share':>6} {'cum':>6}  kernels"
        )
        cumulative = 0.0
        first = members[0]["waves"]
        for position, times in rows[: args.top]:
            share = sum(times) / total if total else 0.0
            cumulative += share
            print(
                f"   {position:>5} {first[position].command_index:>6} "
                f"{statistics.mean(times):>9.2f} {statistics.median(times):>9.2f} "
                f"{max(times):>9.2f} {100 * share:>5.1f}% {100 * cumulative:>5.1f}%  "
                f"{describe_kernels(sig[position], args.width)}"
            )
        print_by_kernel(args, members, factor, unit)
    if shown == 0:
        print(
            f"no signature has at least {args.min_submissions} submissions; "
            f"lower --min-submissions"
        )
    return worst_coverage


def load_journal(paths):
    """Returns ({epoch: gpu_us}, ambiguous_count) for completed commits."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "metal_journal_check.py")
    spec = importlib.util.spec_from_file_location("metal_journal_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    errors = []
    records = module.read_records(paths, errors)
    by_epoch = {}
    ambiguous = set()
    for device_records in module.group_by_device(records).values():
        commits, completes = module.submissions(device_records)
        for seq, commit in commits.items():
            done = [c for c in completes.get(seq, []) if "gpu_us" in c]
            if len(done) != 1 or "epoch" not in commit:
                continue
            epoch = int(commit["epoch"])
            if epoch in by_epoch:
                ambiguous.add(epoch)
            by_epoch[epoch] = int(done[0]["gpu_us"])
    for epoch in ambiguous:
        del by_epoch[epoch]
    return by_epoch, len(ambiguous)


def compare_journal(args, submissions, scale):
    if not scale:
        print("journal comparison needs a tick scale; none in the bundle")
        return None
    by_epoch, ambiguous = load_journal(args.journal)
    ratios = []
    skipped_small = 0
    for submission in submissions:
        gpu_us = by_epoch.get(submission["submission_id"])
        if gpu_us is None:
            continue
        if gpu_us < args.journal_min_us:
            skipped_small += 1
            continue
        busy, span = coverage(submission)
        waves_us = busy * scale / 1000.0
        span_us = span * scale / 1000.0
        ratios.append((waves_us / gpu_us, span_us / gpu_us, submission, gpu_us))
    print()
    print(
        f"journal: {len(by_epoch)} commits with GPU times, {len(ratios)} joined "
        f"submissions >= {args.journal_min_us} us, {skipped_small} smaller "
        f"skipped, {ambiguous} ambiguous epochs dropped"
    )
    if not ratios:
        return None
    wave_ratios = [r[0] for r in ratios]
    span_ratios = [r[1] for r in ratios]
    print(
        f"   sum(waves)/cmdbuf GPU time: median {statistics.median(wave_ratios):.3f}"
        f" min {min(wave_ratios):.3f} max {max(wave_ratios):.3f}"
    )
    print(
        f"   wave span/cmdbuf GPU time:  median {statistics.median(span_ratios):.3f}"
        f" min {min(span_ratios):.3f} max {max(span_ratios):.3f}"
    )
    worst = max(ratios, key=lambda r: abs(1.0 - r[0]))
    print(
        f"   worst: submission {worst[2]['submission_id']} waves "
        f"{worst[0] * worst[3]:.1f} us vs GPU {worst[3]} us"
    )
    return max(abs(1.0 - r) for r in wave_ratios)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("inputs", nargs="+", help=".irpf bundles or JSONL files")
    parser.add_argument("--iree-profile", help="iree-profile binary for .irpf input")
    parser.add_argument("--top", type=int, default=25, help="waves per signature")
    parser.add_argument("--groups", type=int, default=3, help="signatures to show")
    parser.add_argument(
        "--min-submissions",
        type=int,
        default=2,
        help="ignore signatures seen fewer times (one-off prefill or setup)",
    )
    parser.add_argument("--width", type=int, default=110, help="kernel column width")
    parser.add_argument(
        "--check-coverage",
        type=float,
        default=None,
        help="exit 1 unless timed waves cover at least this fraction of every "
        "shown signature's GPU span",
    )
    parser.add_argument(
        "--dispatches",
        help="only command buffers whose dispatch count is in these ranges, "
        "for example 839 or 800-900 or 839,281",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="list command buffer shapes (dispatch and wave counts) and exit",
    )
    parser.add_argument(
        "--journal", nargs="+", default=None,
        help="LOOM_METAL_JOURNAL logs of the same run, for the GPU time join",
    )
    parser.add_argument(
        "--journal-min-us", type=int, default=200,
        help="skip command buffers shorter than this in the journal join",
    )
    parser.add_argument(
        "--check-journal", type=float, default=None,
        help="exit 1 unless every joined submission's wave sum is within this "
        "fraction of its command buffer GPU time",
    )
    args = parser.parse_args()

    dispatch_rows, operation_rows = load(args)
    if not dispatch_rows:
        raise SystemExit("no dispatch_event rows; was the bundle profiled with "
                         "--device_profiling_mode=dispatch-events?")
    submissions = build_submissions(dispatch_rows, operation_rows)
    if not submissions:
        raise SystemExit("no command buffer dispatch events")
    scale = ns_per_tick(dispatch_rows)
    if args.list:
        list_shapes(submissions, scale)
        return 0
    if args.dispatches:
        submissions = filter_dispatch_count(
            submissions, parse_count_ranges(args.dispatches))
        if not submissions:
            raise SystemExit(f"no command buffer has {args.dispatches} "
                             f"dispatches; see --list")
    worst = report(args, submissions, scale)
    status = 0
    if args.journal:
        deviation = compare_journal(args, submissions, scale)
        if args.check_journal is not None:
            if deviation is None:
                print("journal check: FAIL (nothing joined)")
                status = 1
            else:
                verdict = "PASS" if deviation <= args.check_journal else "FAIL"
                print(
                    f"journal check: worst deviation {100 * deviation:.1f}% vs "
                    f"allowed {100 * args.check_journal:.1f}%: {verdict}"
                )
                if verdict != "PASS":
                    status = 1
    if args.check_coverage is not None:
        verdict = "PASS" if worst >= args.check_coverage else "FAIL"
        print(
            f"\ncoverage check: worst {100 * worst:.1f}% vs required "
            f"{100 * args.check_coverage:.1f}%: {verdict}"
        )
        if verdict != "PASS":
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
