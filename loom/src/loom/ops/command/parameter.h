// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SRC_LOOM_OPS_COMMAND_PARAMETER_H_
#define LOOM_SRC_LOOM_OPS_COMMAND_PARAMETER_H_

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Minimum byte alignment of the address every command.parameter view starts
// at. Command-program lowering places each parameter at a multiple of it within
// a root of at least this alignment, the program format records both, and the
// runtime rejects a root binding or parameter offset that breaks it.
#define LOOM_COMMAND_PARAMETER_MINIMUM_ALIGNMENT 256

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // LOOM_SRC_LOOM_OPS_COMMAND_PARAMETER_H_
