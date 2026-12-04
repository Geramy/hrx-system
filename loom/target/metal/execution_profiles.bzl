# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Execution profiles owned by the Loom Metal target provider."""

load("//build_tools/bazel:test_resources.bzl", "GPU_DEVICE_RESOURCE_GROUP")
load("//loom/build_tools/bazel:defs.bzl", "loom_execution_profile")
load(
    "//loom/requirements:defs.bzl",
    "ARCH_METAL",
    "ARCH_VM",
    "ARTIFACT_METAL_METALLIB",
    "ARTIFACT_VM_BINARY",
    "EXECUTE_IREE_HAL",
    "EXECUTE_IREE_VM",
)
load(
    "//runtime/requirements:defs.bzl",
    "HAL_METAL",
    "METAL_DEVICE_RESOURCE",
)

def metal_execution_profile(name, runner_args = [], tags = []):
    """Defines native Metal execution through the IREE HAL Metal driver."""
    return loom_execution_profile(
        name = name,
        build_requirements = [
            ARCH_METAL,
            ARCH_VM,
            ARTIFACT_METAL_METALLIB,
            ARTIFACT_VM_BINARY,
            EXECUTE_IREE_HAL,
            EXECUTE_IREE_VM,
            HAL_METAL,
        ],
        executor = "hardware",
        resource_group = GPU_DEVICE_RESOURCE_GROUP,
        run_requirements = [METAL_DEVICE_RESOURCE],
        runner_args = ["--device=metal"] + runner_args,
        tags = tags,
        target_class = "gpu",
        target_family = "metal",
    )

METAL_HARDWARE_PROFILE = metal_execution_profile(name = "metal_hardware")
