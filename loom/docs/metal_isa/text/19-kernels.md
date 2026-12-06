# Complete matrix kernels {#kernels}

The kernels in this chapter multiply whole matrices. Those in Loom write the
tiles out by hand and show every instruction; those in MSL leave this to the
library.

## Choosing a type

!table: Kernels by type
| Weights | Loom | MSL | Remark |
|---|---|---|---|
| `f16` | [yes](#kernel-loom-f16) | [yes](#kernel-msl) | Fastest floating-point form |
| `bf16` | [yes](#kernel-loom-bf16) | [yes](#kernel-msl) | Wider range than `f16`, fewer digits |
| `f32` | [`tf32` tiles](#i-mma16-float) | [yes](#kernel-msl) | Full precision on the 8x8 instruction; see [matmul2d](#i-matmul2d) |
| `i8` | [yes](#kernel-loom-i8) | [yes](#kernel-msl) | Exact 32-bit sums |
| `i4` | no | [yes](#kernel-msl) | 34.6 TFLOP/s; needs a tensor that the host made |

## Loom: f16 {#kernel-loom-f16}

Each SIMD-group computes one 32x32 tile of C. A step of the loop multiplies a
32x32 tile of A by a 32x32 tile of B. The first half of the kernel computes the
row and column of the elements that this lane holds.

!example loom/gemm_f16.loom Loom

The `vector.mma` becomes eight of these calls:

!air loom/gemm_f16.loom AIR

## Loom: bf16 {#kernel-loom-bf16}

The loop and the tiles are those of the `f16` kernel. `bf16` values are moved as
integers and become `bfloat` at the matrix instruction.

!example loom/gemm_bf16.loom Loom

## Loom: i8 {#kernel-loom-i8}

Signed bytes in, 32-bit sums out.

!example loom/gemm_i8.loom Loom

!air loom/gemm_i8.loom AIR

## MSL {#kernel-msl}

Dispatch these kernels with one threadgroup of 128 threads for each 64x64 tile of
C. Compile with `-std=metal4.0 -mmacosx-version-min=26.2`, or `26.4` for the
4-bit kernel.

The `f16` kernel is the example of the [matmul2d](#i-matmul2d) entry.

### bf16

!example msl/matmul_bf16.metal MSL

### f32

!example msl/matmul_f32.metal MSL

### i8

!example msl/matmul_i8.metal MSL

### i4

The weights are `int4b_format`. The tensor has to be an argument: it cannot be
made inside the kernel. Its rows start at multiples of 128 bytes.

!example msl/matmul_i4.metal MSL

## MSL: 8x8 instructions

This kernel runs on every GPU since Apple7.

!example msl/matmul_8x8.metal MSL
