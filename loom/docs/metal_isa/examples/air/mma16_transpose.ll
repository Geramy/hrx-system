; Copyright 2026 The IREE Authors
;
; Licensed under the Apache License v2.0 with LLVM Exceptions.
; See https://llvm.org/LICENSE.txt for license information.
; SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
;@ air: call .*air.simdgroup_matrix
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @mma16_transpose(<8 x bfloat> addrspace(1)* %a, <8 x bfloat> addrspace(1)* %b,
    <8 x float> addrspace(1)* %c, i32 %lane) {
  ; C += transpose(A) * B, bf16 inputs, f32 sums.
  %pa = getelementptr <8 x bfloat>, <8 x bfloat> addrspace(1)* %a, i32 %lane
  %pb = getelementptr <8 x bfloat>, <8 x bfloat> addrspace(1)* %b, i32 %lane
  %pc = getelementptr <8 x float>, <8 x float> addrspace(1)* %c, i32 %lane
  %va = load <8 x bfloat>, <8 x bfloat> addrspace(1)* %pa, align 2
  %vb = load <8 x bfloat>, <8 x bfloat> addrspace(1)* %pb, align 2
  %vc = load <8 x float>, <8 x float> addrspace(1)* %pc, align 4
  %sum = call fast <8 x float> @air.simdgroup_matrix_16x16x16_multiply_accumulate.f.f.v8f32.v8bf16.v8bf16.v8f32(<8 x bfloat> %va, i1 true, <8 x bfloat> %vb, i1 false, <8 x float> %vc)
  store <8 x float> %sum, <8 x float> addrspace(1)* %pc, align 4
  ret void
}

declare <8 x float> @air.simdgroup_matrix_16x16x16_multiply_accumulate.f.f.v8f32.v8bf16.v8bf16.v8f32(<8 x bfloat>, i1, <8 x bfloat>, i1, <8 x float>)

!air.kernel = !{!0}
!air.version = !{!10}
!air.language_version = !{!11}
!0 = !{void (<8 x bfloat> addrspace(1)*, <8 x bfloat> addrspace(1)*, <8 x float> addrspace(1)*, i32)* @mma16_transpose, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"char", !"air.arg_name", !"a"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"char", !"air.arg_name", !"b"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"char", !"air.arg_name", !"c"}
!6 = !{i32 3, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lane"}
!10 = !{i32 2, i32 8, i32 0}
!11 = !{!"Metal", i32 4, i32 0, i32 0}
