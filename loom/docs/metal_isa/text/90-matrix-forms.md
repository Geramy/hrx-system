# Matrix types and shapes {#matrix-forms}

## Shapes

!table: Shapes of one multiply-accumulate (rows x columns x inner size)
| Form | Shapes |
|---|---|
| AIR, ALUs | 8x8x8 |
| AIR, neural accelerator | 16x16x16 |
| Loom `vector.mma` on Apple10 | 16x16x32, 16x32x16, 32x16x16, 16x32x32, 32x16x32, 32x32x16, 32x32x32 |
| Loom `vector.mma` with smaller tiles | 8x8x8, and 16x16x16 made of 8x8x8 |
| MSL `simdgroup_matrix` | 8x8x8 |
| MSL `matmul2d` | any; rows and columns in multiples of 8, one of them of 16, and inner size in multiples of 16 for full speed |

## Types of the 8x8x8 instruction

The inputs and the sum can each be `f16`, `bf16` or `f32`, in all 27
combinations. MSL offers those where both inputs have one type. There is no form
for 8-bit integers.

## Types of the 16x16x16 instruction

The tables show which forms the GPU compiler accepts. *Library* marks those that
Apple's tensor library uses, and *Loom* those that Loom emits. A form without the
first mark may compute something other than its name suggests. `f32`
inputs are cut to 11 significant bits.

!insert matrix_forms

## Types of matmul2d

!insert matmul_types
