# Tensors {#tensor-ops}

A tensor is a view of memory with a shape. MSL 4.0 has tensors as arguments and
as values, and the library Metal Performance Primitives multiplies them.
`matmul2d` chooses the loops, the loads and the matrix instructions; it is the
only way to the neural accelerator from MSL.

The first dimension of a tensor is the innermost one. A matrix with M rows and N
columns has the extents (N, M).

Loom does not use these functions. Its matrix kernels load tiles and call the
[16x16x16 instruction](#i-mma16-float) themselves.

@entry tensor-access
title: Tensor argument
air: i8 addrspace(1)* @air.get_data_pointer_global_tensor.s.i32.global(tensor addrspace(1)* t, i16 rank, i8* index)
air: i32 @air.get_extent_global_tensor.i32(tensor addrspace(1)* t, i16 rank, i16 dimension)
msl: `tensor`, `get_extent`, `get_stride`, `slice`
types: Elements of `i8` to `i32`, `f16`, `bf16`, `f32`; from macOS 26.4 `int4b_format` and `uint4b_format`; from macOS 27 the 2-bit and small floating-point formats
since: MSL 4.0; Apple7; macOS 26
covers: air.(get_data_pointer|get_data_pointer_typed|get_extent|get_stride|get_stride_bytes|load|store|load_aligned|store_aligned)_(global|private)_tensor air.slice_private_tensor_global_tensor air.get_data_pointer_typed_.*
examples: msl/tensor_access.metal
---
A tensor that the host binds like a buffer. It carries its own extents and
strides.
@notes
- Access with `[]` outside the tensor is undefined. The functions `get` and `set`
  check the index: a load outside returns the default value, and a store outside
  does nothing.
@end

@entry tensor-inline
title: Tensor over a buffer
air: void @air.init_strided_private_tensor.i32.global(tensor* t, i16 rank, i8 addrspace(1)* data, i8* extents, i8* strides, i8 type)
air: void @air.slice_private_tensor_private_tensor.s.i32(tensor* result, tensor* t, i16 rank, i8* origin, i8* extents)
msl: `tensor_inline`, `dextents`, `extents`, `slice`
types: As [tensor argument](#i-tensor-access), without the 4-bit and 2-bit formats. Type codes: 0 `f32`, 1 `f16`, 2 `bf16`, 3 `i8`, 4 `u8`, 5 `i16`, 6 `u16`, 7 `i32`, 8 `u32`
since: MSL 4.0; Apple7; macOS 26
covers: air.init_strided_private_tensor air.slice_private_tensor_private_tensor air.get_descriptor_size_tensor
examples: msl/tensor_inline.metal
---
Makes a tensor inside the kernel, from a pointer and extents. Taking a slice
moves the origin; it copies nothing.
@end

@entry cooperative-tensor
title: Cooperative tensor
air: i8* @__tensorops_impl_matmul2d_op_cooperative_destination_tensor_get_element_pointer(...)
msl: `cooperative_tensor`, `get_destination_cooperative_tensor`, `get_capacity`, `is_valid_element`
since: MSL 4.0; macOS 26 for results, macOS 26.3 for inputs
examples: msl/cooperative_tensor.metal
---
The result of a matrix multiplication, still in the registers of the lanes. The
kernel can change the elements before it stores them, which saves a second pass
over memory.
@notes
- Each lane sees the elements that it holds. The library decides which those are.
- Some elements may lie outside the tensor. Test with `is_valid_element`.
@end

@entry matmul2d
title: Matrix multiplication
air: void @__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f16(descriptor*, i8* a, i32 kind, i8* b, i32 kind, i8* c, i32 kind, i32 simdgroups)
msl: `matmul2d`, `matmul2d_descriptor`, `execution_simdgroups`
types: 69 combinations, listed in [Appendix A](#matrix-forms)
since: MSL 4.0; Apple7, with the neural accelerator from Apple10; macOS 26
rate: 64.7 TFLOP/s for `f16`
examples: msl/matmul_f16.metal
---
Multiplies two matrices: C = A x B, or C = A x B + C. The descriptor gives the
size of the result and flags for transposed inputs.
@notes
- Call it from all threads of as many SIMD-groups as `execution_simdgroups` says.
- The result of one call should be at least 32x32 per SIMD-group. Four
  SIMD-groups with a 64x64 tile is a good choice.
- A dynamic K makes the call loop over the whole inner dimension.
- With an `f32` input, it runs on the 8x8 instruction in full precision. Set
  `relaxed_precision` in the descriptor to run on the neural accelerator, which
  [cuts `f32` inputs](#i-mma16-float) to 11 bits.
- Constant extents spare the library its bounds checks.
- Set the deployment target to macOS 26.2 or later. Older targets use other
  entry points of the library.
@end

@entry convolution2d
title: Convolution
air: void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f16(descriptor*, ...)
msl: `convolution2d`, `convolution2d_descriptor`
since: MSL 4.0; macOS 26
examples: msl/convolution2d.metal
---
Convolves an image of shape (channels, width, height, batch) with a filter.
@end
