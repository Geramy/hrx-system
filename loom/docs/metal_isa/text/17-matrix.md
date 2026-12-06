# Matrix instructions {#matrix-ops}

The GPU offers two ways to multiply matrices in registers:

!table: Matrix instructions
| | 8x8 | 16x16x16 |
|---|---|---|
| Hardware | ALUs | neural accelerator |
| Since | Apple7 | Apple10 |
| Inputs | `f16`, `bf16`, `f32` | `f16`, `bf16`, `f32`, 8-bit integers |
| In MSL | `simdgroup_matrix` | `matmul2d` from Metal Performance Primitives |
| In Loom | `vector.mma` | `vector.mma` |

The 16x16x16 instruction is the fastest arithmetic of the GPU by far. MSL cannot
name it: the function `matmul2d` calls a library that contains it. Loom emits it
directly, for the shapes and types in [Appendix A](#matrix-forms).

A matrix instruction involves all 32 lanes of a SIMD-group; each lane passes its
part of the tiles and gets its part of the result. See
[Matrix tiles in registers](#lane-layouts).

@entry mma16-float
title: 16x16x16 multiply-accumulate, floating point
air: <8 x C> @air.simdgroup_matrix_16x16x16_multiply_accumulate.f.f.v8C.v8A.v8B.v8C(<8 x A> a, i1 transpose_a, <8 x B> b, i1 transpose_b, <8 x C> c)
msl: `matmul2d` uses it
loom: `vector.mma` with `vector.fragment` operands; `f16`, `bf16` and `tf32` inputs, `f32` sums; also `f16` or `bf16` sums if both inputs have that type
types: *A*, *B* and *C* are `f16`, `bf16` or `f32`, in any combination
since: Apple10; macOS 26
rate: 66.2 TFLOP/s, whatever the types
covers: air.simdgroup_matrix_16x16x16_multiply_accumulate air.supports_family
also: 16x16x16, neural accelerator, air.supports_family
examples: loom/mma_16x16x32_f16.loom loom/mma_16x16x32_bf16.loom loom/mma_16x16x32_tf32.loom air/mma16_f32.ll air/mma16_bf16_f32.ll air/mma16_f16_f16.ll air/mma16_transpose.ll
---
Multiplies two 16x16 tiles and adds the product to a third. Each lane holds eight
elements of each tile.
@op
for each m, n in 0 to 15
  C[m][n] = C[m][n] + sum over k in 0 to 15 of A[m][k] * B[k][n]

transpose_a: A[k][m] in place of A[m][k]
transpose_b: B[n][k] in place of B[k][n]
@notes
- **`f32` inputs lose precision.** The instruction cuts each to 11 significant
  bits, toward zero, before it multiplies. The sums keep full `f32` precision, and
  `f16` and `bf16` inputs are exact. For exact `f32` inputs, use the
  [8x8 instruction](#i-sgm8-mma).
- Loom calls the shortened type `tf32`, and a kernel must ask for it: the fragment
  takes the `f32` bits as `i32` and names `tf32` in its schema. A plain `f32`
  fragment is never shortened.
- The transpose flags must be constants. Loom always passes false.
- Larger products take several calls. Loom writes a 32x32x32 product as eight.
- All 32 lanes must be active. The instruction does not exist before Apple10; a
  kernel for several families tests `air.supports_family(i32 1010)` first.
- Loom converts the sums to `f32` and back if the accumulator is `f16` or `bf16`.
  The instruction itself also takes 16-bit sums. They are no faster, and every
  call rounds them.
@end

@entry mma16-int
title: 16x16x16 multiply-accumulate, 8-bit integers
air: <8 x i32> @air.simdgroup_matrix_16x16x16_widening_multiply_accumulate.s.s.v8i32.v8i8.v8i8.v8i32(<8 x i8> a, i1 transpose_a, <8 x i8> b, i1 transpose_b, <8 x i32> c)
msl: `matmul2d` uses it
loom: `vector.mma` on `i8` fragments with `i32` sums
types: 8-bit inputs, signed or unsigned (`.s` or `.u` for each); `i32` sums
since: Apple10; macOS 26
rate: 131.5 x 10^12 operations per second, counting a multiply-add as two, in all versions
covers: air.simdgroup_matrix_16x16x16_widening_multiply_accumulate air.simdgroup_matrix_16x16x16_(fast_|widening_)?multiply_accumulate(_saturate)?
examples: loom/mma_16x16x32_i8.loom air/mma16_u8_i8.ll
---
Multiplies two tiles of bytes and adds the exact products to 32-bit sums.
@op
for each m, n in 0 to 15
  C[m][n] = C[m][n] + sum over k in 0 to 15 of A[m][k] * B[k][n]
@notes
- The sums wrap around. Signed bytes cannot overflow them before 131,072 products
  have been added, unsigned bytes not before 33,026.
- Twice as fast as `f16`, but only if little else happens: a kernel that rescales
  the sums of each 32-column block to floating point reached 14 to 28 x 10^12
  operations per second.
- Versions named `multiply_accumulate` and `fast_multiply_accumulate` give the same
  results.
- With the ending `_saturate`, sums that overflow stop at the largest or smallest
  `i32`.
- Both flags transpose, as in the floating-point form.
@end

@entry sgm8-mma
title: 8x8 multiply-accumulate
air: <64 x C> @air.simdgroup_matrix_8x8_multiply_accumulate.v64C.v64A.v64B.v64C(<64 x A> a, <64 x B> b, <64 x C> c)
msl: `simdgroup_multiply_accumulate`, `simdgroup_multiply`, `simdgroup_matrix`
loom: `vector.mma` on 8x8 fragments
types: *A*, *B* and *C* are `f16`, `bf16` or `f32`
since: Apple7
rate: 12.3 TFLOP/s for `f32`
covers: air.simdgroup_matrix_8x8_multiply_accumulate
examples: msl/sgm8_mma.metal loom/mma_8x8x8.loom
---
Multiplies two 8x8 tiles and adds the product to a third. Each lane holds two
elements of each tile.
@op
for each m, n in 0 to 7
  C[m][n] = C[m][n] + sum over k in 0 to 7 of A[m][k] * B[k][n]
@notes
- On an M5, use the 16x16x16 instruction for `f16`, `bf16` and 8-bit inputs. The
  8x8 instruction is the one that multiplies `f32` in full precision.
- The AIR types have 64 elements, as if every lane held the whole tile. A lane
  may only rely on its own two.
@end

@entry sgm8-load
title: 8x8 load and store
air: <64 x T> @air.simdgroup_matrix_8x8_load.v64T.p1T(T addrspace(1)* p, <2 x i64> shape, <2 x i64> stride, <2 x i64> origin)
air: void @air.simdgroup_matrix_8x8_store.v64T.p1T(<64 x T> x, T addrspace(1)* p, <2 x i64> shape, <2 x i64> stride, <2 x i64> origin)
msl: `simdgroup_load`, `simdgroup_store`
loom: `vector.fragment.load`, `vector.fragment.store`
types: `f16`, `bf16`, `f32`; device or threadgroup memory
since: Apple7
covers: air.simdgroup_matrix_8x8_(load|store)(_bf16)?
examples: msl/sgm8_load_store.metal
---
Moves an 8x8 tile between memory and registers. Each lane reads its own two
elements.
@notes
- For a matrix with *w* elements per row: shape = (w, 8), stride = (1, w).
- For a transposed tile: shape = (8, w), stride = (w, 1).
- `origin` is the column and row of the tile's first element.
@end

@entry sgm8-init
title: 8x8 constants
air: <64 x T> @air.simdgroup_matrix_8x8_init_filled.v64T.T(T x)
air: <64 x T> @air.simdgroup_matrix_8x8_init_diag.v64T.T(T x)
msl: `make_filled_simdgroup_matrix`, `simdgroup_matrix(T)`
types: `f16`, `bf16`, `f32`
since: Apple7
covers: air.simdgroup_matrix_8x8_init_filled air.simdgroup_matrix_8x8_init_diag air.simdgroup_matrix_8x8_get_.*
examples: msl/sgm8_init.metal
---
Makes a tile with the same value everywhere, or on the diagonal only.
@end
