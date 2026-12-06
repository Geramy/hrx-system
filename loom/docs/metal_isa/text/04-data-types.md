# Data types {#data-types}

## Floating point

!figure formats_float: Floating-point formats

`f32`, `f16` and `bf16` are register types. The 8-bit and 4-bit formats exist
only in memory and need MSL 4.1. MSL calls them `metal_fp8_e5m2_format`,
`metal_fp8_e4m3_format` and `metal_fp4_e2m1_format`.

**Subnormal numbers.** Arithmetic on `f32` treats numbers below 2^-126 as zero,
in inputs and in results. No compiler option changes this. It includes
comparisons, rounding and logarithms: rounding a tiny positive number up gives 0,
not 1. Loads, stores and bit casts keep subnormal numbers, and so does arithmetic
on `f16`.

**Brain float.** A `bf16` value converts to `f32` exactly. The reverse direction
rounds, and `air.convert` to `bf16` replaces subnormal results by zero. `bf16`
arithmetic is slow because each operation goes through `f32`; its purpose is
matrix inputs.

**No double precision.** The GPU has no 64-bit floating point.

## Integers

!figure formats_int: Integer formats

8-bit integers are register types. 4-bit and 2-bit integers exist in memory, as
the element types of tensors: `int4b_format`, `uint4b_format`, `int2b_format`
and `uint2b_format`. A kernel that reads them without a tensor loads bytes and
extracts fields, as in the [bit field](#i-int-bitfield) entry.

64-bit integers work, but Apple's compiler builds them from 32-bit operations.

## Quantized blocks

Model files in GGUF format store weights in blocks. The GPU has no instruction
for them; kernels load the bytes and compute the weights.

!figure block_formats: GGUF block formats, with byte offsets

!table: Weight of element i
| Format | Weight | Where the codes are |
|---|---|---|
| Q8_0 | d x code[i] | signed byte 2 + i |
| Q4_K | d x s[g] x code[i] - dmin x m[g], g = i / 32 | 64 elements per 32 bytes: the low four bits of byte b hold element b, the high four bits element b + 32 |
| Q5_K | as Q4_K | low four bits as Q4_K, from byte 48; bit g of byte 16 + i % 32 is the fifth bit |
| Q6_K | d x s[i / 16] x (code[i] - 32) | 128 elements per 64 bytes of low bits and 32 bytes of high bits |

In Q4_K and Q5_K, the 12 bytes of scales hold eight 6-bit scales s and eight
6-bit minimums m. For groups 0 to 3, s is the low six bits of bytes 4 to 7 and m
the low six bits of bytes 8 to 11. For groups 4 to 7, the low four bits of s and
m are the two halves of bytes 12 to 15, and their top two bits are the top two
bits of bytes 4 to 7 and 8 to 11.

## Matrix tiles in registers {#lane-layouts}

A matrix instruction works on a tile that is spread over the 32 lanes of a
SIMD-group. Each lane holds its part in a vector register. Apple does not
document which element is where; the layouts below were found by running the
instructions.

### The 8x8 tile

Each lane holds two elements. In AIR the tile is one `<64 x T>` value.

!figure lanes_8x8: Elements of an 8x8 tile

```op
row = (lane / 2) % 4 + 4 * (lane / 16)
col = 2 * (lane % 2) + 4 * ((lane / 8) % 2) + e       // e = 0, 1
```

### The 16x16 tile

Each lane holds eight elements: four neighbors in one row, and four in the same
columns eight rows below.

!figure lanes_16x16: Elements of a 16x16 tile; lane 5 is highlighted

```op
row = (lane / 2) % 4 + 4 * (lane / 16) + 8 * (e / 4)  // e = 0 to 7
col = 4 * (lane % 2) + 8 * ((lane / 8) % 2) + e % 4
```

The left input, the right input and the sum use the same layout, whatever their
types.

### Larger tiles

A 32x32 tile is a grid of 16x16 tiles in row order. A lane holds its eight
elements of the first tile, then of the second, and so on.

!figure matmul_shapes: A 32x32x32 multiply-accumulate from eight 16x16x16 calls
