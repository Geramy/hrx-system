#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Reads Metal submission journals written with LOOM_METAL_JOURNAL.

report: summarizes journals after an incident: per process and device, the
command buffers committed but never completed (the work the GPU still held),
watchdog warnings, failed command buffers and slow commits.

check: validates a journal from a healthy run: every record is well formed,
every commit has exactly one successful completion with GPU times, every
device was destroyed with nothing unretired, and no watchdog fired.

The record format is documented in runtime/src/iree/hal/driver/metal/journal.h.
"""

import argparse
import sys
from collections import defaultdict

PREFIX = "loom.metal.v1"


def parse_fields(text):
    """Parses space-separated key=value fields with quoted, escaped values."""
    fields = {}
    i = 0
    n = len(text)
    while i < n:
        while i < n and text[i] == " ":
            i += 1
        if i >= n:
            break
        eq = text.find("=", i)
        if eq < 0:
            raise ValueError(f"field without '=' at offset {i}")
        key = text[i:eq]
        i = eq + 1
        if i < n and text[i] == '"':
            i += 1
            value = []
            while i < n and text[i] != '"':
                if text[i] == "\\" and i + 1 < n:
                    escape = text[i + 1]
                    if escape == "n":
                        value.append("\n")
                    elif escape == "r":
                        value.append("\r")
                    elif escape == "t":
                        value.append("\t")
                    elif escape == "x" and i + 3 < n:
                        value.append(chr(int(text[i + 2 : i + 4], 16)))
                        i += 2
                    else:
                        value.append(escape)
                    i += 2
                else:
                    value.append(text[i])
                    i += 1
            if i >= n:
                raise ValueError("unterminated quoted value")
            i += 1
            fields[key] = "".join(value)
        else:
            end = text.find(" ", i)
            end = n if end < 0 else end
            fields[key] = text[i:end]
            i = end
    return fields


def read_records(paths, errors):
    records = []
    for path in paths:
        with open(path, "rb") as file:
            for line_number, raw in enumerate(file, 1):
                where = f"{path}:{line_number}"
                if not raw.endswith(b"\n"):
                    errors.append(f"{where}: record does not end in a newline")
                line = raw.decode("utf-8", "replace").rstrip("\n")
                if not line.startswith(PREFIX + " "):
                    errors.append(f"{where}: missing {PREFIX} prefix")
                    continue
                try:
                    fields = parse_fields(line[len(PREFIX) + 1 :])
                except ValueError as error:
                    errors.append(f"{where}: {error}")
                    continue
                for key in ("ts", "mono_ns", "pid", "dev", "ev"):
                    if key not in fields:
                        errors.append(f"{where}: missing {key}")
                fields["_where"] = where
                records.append(fields)
    return records


def group_by_device(records):
    devices = defaultdict(list)
    for record in records:
        devices[(record.get("pid"), record.get("dev"))].append(record)
    return devices


def submissions(device_records):
    commits = {}
    completes = defaultdict(list)
    for record in device_records:
        if record["ev"] == "commit":
            commits[record["seq"]] = record
        elif record["ev"] == "complete":
            completes[record["seq"]].append(record)
    return commits, completes


def describe(record):
    return (
        f"seq={record.get('seq')} epoch={record.get('epoch')} "
        f"origin={record.get('origin')} kernels={record.get('kernels')} "
        f"grids={record.get('grids')}"
    )


def report(records):
    for (pid, dev), device_records in sorted(group_by_device(records).items()):
        create = next((r for r in device_records if r["ev"] == "device_create"), {})
        destroy = next((r for r in device_records if r["ev"] == "device_destroy"), None)
        last = device_records[-1]
        print(
            f"== pid={pid} dev={dev} proc={create.get('proc', '?')} "
            f"name={create.get('name', '?')} family={create.get('family', '?')} "
            f"arch={create.get('arch', '?')}"
        )
        print(
            f"   first={device_records[0]['ts']} last={last['ts']} "
            f"records={len(device_records)} "
            f"destroyed={'yes' if destroy else 'NO (process ended without teardown)'}"
        )
        commits, completes = submissions(device_records)
        last_mono = int(last["mono_ns"])
        unretired = [c for seq, c in commits.items() if seq not in completes]
        print(f"   commits={len(commits)} unretired={len(unretired)}")
        for record in unretired:
            age_ms = (last_mono - int(record["mono_ns"])) // 1000000
            print(
                f"   UNRETIRED {describe(record)} committed={record['ts']} "
                f"age_at_last_record_ms={age_ms}"
            )
        for record in device_records:
            event = record["ev"]
            if event == "watchdog":
                print(
                    f"   WATCHDOG {record['ts']} seq={record.get('seq')} "
                    f"age_ms={record.get('age_ms')} kernels={record.get('kernels')}"
                )
            elif event == "complete" and (
                record.get("status") != "completed" or record.get("hal_status") != "OK"
            ):
                error = (record.get("error") or "").encode("unicode_escape")
                print(
                    f"   FAILED {record['ts']} seq={record.get('seq')} "
                    f"status={record.get('status')} "
                    f"hal_status={record.get('hal_status')} "
                    f"error={error.decode()} encoders={record.get('encoders')}"
                )
            elif event in ("commit_slow", "abandon"):
                print(f"   {event.upper()} {record['ts']} seq={record.get('seq')}")
        timed = [
            (int(r["gpu_us"]), r)
            for rs in completes.values()
            for r in rs
            if "gpu_us" in r
        ]
        for gpu_us, record in sorted(timed, key=lambda t: -t[0])[:5]:
            commit = commits.get(record["seq"], {})
            print(
                f"   slowest gpu_us={gpu_us} seq={record['seq']} "
                f"kernels={commit.get('kernels')}"
            )
    return 0


def check(records, errors, expect_kernels, expect_debug_groups,
          expect_abandons=()):
    allowed_abandons = list(expect_abandons)
    devices = group_by_device(records)
    if not devices:
        errors.append("journal has no records")
    for (pid, dev), device_records in devices.items():
        name = f"pid={pid} dev={dev}"
        create = [r for r in device_records if r["ev"] == "device_create"]
        destroy = [r for r in device_records if r["ev"] == "device_destroy"]
        if len(create) != 1:
            errors.append(f"{name}: expected one device_create, found {len(create)}")
        if len(destroy) != 1:
            errors.append(
                f"{name}: expected one device_destroy, found {len(destroy)}"
            )
        elif destroy[0].get("unretired") != "0":
            unretired = destroy[0].get("unretired")
            errors.append(f"{name}: device_destroy reports unretired={unretired}")
        if create and expect_debug_groups and create[0].get("debug_groups") != "1":
            errors.append(f"{name}: debug groups were not enabled")
        commits, completes = submissions(device_records)
        if not commits:
            errors.append(f"{name}: no command buffers were committed")
        for seq, commit in commits.items():
            matches = completes.get(seq, [])
            if len(matches) != 1:
                errors.append(f"{name}: seq={seq} has {len(matches)} complete records")
                continue
            complete = matches[0]
            where = complete["_where"]
            if (
                complete.get("status") != "completed"
                or complete.get("hal_status") != "OK"
            ):
                errors.append(f"{name}: seq={seq} failed: {where}")
            if "gpu_us" not in complete or int(complete["gpu_us"]) < 0:
                errors.append(f"{name}: seq={seq} has no GPU time: {where}")
        for seq in completes:
            if seq not in commits:
                errors.append(f"{name}: complete without commit for seq={seq}")
        for record in device_records:
            if record["ev"] == "abandon" and record.get("status") in allowed_abandons:
                allowed_abandons.remove(record["status"])
                continue
            if record["ev"] in ("watchdog", "abandon"):
                event, where = record["ev"], record["_where"]
                errors.append(f"{name}: unexpected {event}: {where}")
    for kernel in expect_kernels:
        loaded = any(
            kernel in r.get("names", "").split(",")
            for r in records
            if r["ev"] == "executable_load"
        )
        dispatched = any(
            k.split("*")[0] == kernel
            for r in records
            if r["ev"] == "commit"
            for k in r.get("kernels", "").split(",")
        )
        if not loaded:
            errors.append(f"kernel {kernel} not found in any executable_load record")
        if not dispatched:
            errors.append(f"kernel {kernel} not found in any commit record")
    for error in errors:
        print(f"FAIL {error}")
    if not errors:
        print(f"OK {len(records)} records from {len(devices)} device(s)")
    return 1 if errors else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)
    report_parser = subparsers.add_parser("report", help="summarize journals")
    report_parser.add_argument("journals", nargs="+")
    check_parser = subparsers.add_parser("check", help="validate a healthy run")
    check_parser.add_argument("journals", nargs="+")
    check_parser.add_argument("--expect-kernel", action="append", default=[])
    check_parser.add_argument("--expect-debug-groups", action="store_true")
    check_parser.add_argument(
        "--expect-abandon", action="append", default=[], metavar="STATUS",
        help="allow one abandoned submission with this status per use")
    args = parser.parse_args()
    errors = []
    records = read_records(args.journals, errors)
    if args.command == "report":
        for error in errors:
            print(f"MALFORMED {error}")
        return report(records)
    return check(records, errors, args.expect_kernel, args.expect_debug_groups,
                 args.expect_abandon)


if __name__ == "__main__":
    sys.exit(main())
