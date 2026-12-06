# Conversion instructions {#convert-ops}

@entry convert-int-float
title: Integer to and from floating point
air: U @air.convert.f.U.s.T(T x)
air: U @air.convert.s.U.f.T(T x)
air: U sitofp T x to U
air: U fptosi T x to U
msl: `float(x)`, `half4(x)`, `int(x)` and the other constructors
loom: `scalar.sitofp`, `scalar.uitofp`, `scalar.fptosi`, `scalar.fptoui`, and the same names in `vector`
types: 8 to 64-bit integers, `f16`, `f32`, and vectors. The name holds the kind (`f`, `s` or `u`) and type of the result, then those of the input
covers: air.convert
examples: msl/convert_int_float.metal loom/convert_int_float.loom
---
Converts the value. Toward floating point it rounds to the nearest value; toward
integers it drops the fraction.
@notes
- The name can also ask for a rounding mode or for saturation:
  `air.convert.s.i32.f.f32.rtn`, for example, rounds down. MSL offers no function
  for these.
- MSL uses `air.convert`; Loom uses the LLVM instructions.
- Direct conversion from `i8` to `f16` is one instruction; there is no need to go
  through `i32` or `f32`.
@end

@entry convert-float-float
title: Between floating-point types
air: U fpext T x to U
air: U fptrunc T x to U
air: U @air.convert.f.U.f.T(T x)
msl: `float(x)`, `half(x)`, `bfloat(x)`
loom: `scalar.extf`, `scalar.fptrunc`, and the same names in `vector`
types: `f16`, `bf16`, `f32`, and vectors
rate: narrowing `f32` to `bf16`: 5.7 x 10^12 per second with `air.convert`, 0.85 x 10^12 with integer operations
covers: air.convert
examples: msl/convert_float_float.metal loom/convert_float_float.loom
---
Widening is exact. Narrowing rounds to the nearest value.
@notes
- On M5, a kernel that narrowed the results of `exp2` and `tanh` to `bf16` with
  `air.convert` got `f16` encodings. When this happens is not known: test every use.
- Narrowing to `bf16` with `air.convert` replaces subnormal results by zero. Loom
  narrows to `bf16` with integer operations, which take about ten instructions and
  have neither problem. A `bf16` value can be taken apart as an `i16`, and it is the upper
  half of an `f32`.
- Keep `bf16` values that only pass through in integer registers: moving them as
  `bfloat` can change NaNs and subnormal numbers.
@end

@entry convert-int-int
title: Between integer types
air: U sext T x to U
air: U zext T x to U
air: U trunc T x to U
msl: `int(x)`, `uchar(x)` and the other constructors
loom: `scalar.extsi`, `scalar.extui`, `scalar.trunci`, and the same names in `vector`
examples: msl/convert_int_int.metal loom/convert_int_int.loom
---
Widens with the sign or with zeros, or keeps the low bits.
@end

@entry bitcast
title: Reinterpret bits
air: U bitcast T x to U
msl: `as_type`
loom: `scalar.bitcast`, `vector.bitcast`
types: Any two types of the same total width
examples: msl/bitcast.metal loom/bitcast.loom
---
Keeps the bits and changes the type. It costs nothing: the compiler often folds
it into the load, as below.
@notes
- A vector can become a scalar: four `i8` values and one `i32` share a register.
@end

@entry pack-norm
title: Normalized integers
air: <4 x float> @air.unpack.snorm4x8.v4f32(i32 x)
air: i32 @air.pack.unorm4x8.v4f32(<4 x float> x)
msl: `unpack_snorm4x8_to_float`, `unpack_unorm4x8_to_float`, `pack_float_to_unorm4x8`, `unpack_unorm2x16_to_half`, and others
types: `snorm4x8`, `unorm4x8`, `snorm2x16`, `unorm2x16`, `unorm10a2`, `unorm565` and others, to and from `f16` and `f32`
covers: air.(un)?pack\.[su]norm.*
examples: msl/pack_unpack_norm.metal
---
Converts between a vector and packed integers that stand for values from 0 to 1
or from -1 to 1. One instruction unpacks four bytes to four `f32` values, scaled.
@op
unpack_snorm4x8:  result[i] = max(byte[i] / 127.0, -1.0)
pack_unorm4x8:    byte[i]   = round(saturate(x[i]) * 255.0)
@end

@entry pack-numeric
title: Packed 4-bit and 8-bit numbers
air: <16 x half> @air.unpack.s.pn16i4.f.v16f16(<8 x i8> x)
air: <4 x i8> @air.pack.f.pn4e4m3.f.v4f16(<4 x half> x, i8 rounding, i8 saturate)
msl: `unpack`, `pack`, `packed_numeric_type`
types: `int4b`, `uint4b`, `int2b`, `uint2b`, fp4 and fp8 formats; to and from `i8`, `f16`, `bf16`, `f32`
since: MSL 4.1, macOS 27
covers: air.pack air.unpack air.pack_bf16 air.unpack_bf16
examples: msl/unpack_numeric.metal msl/pack_numeric.metal
---
Unpacks a group of small numbers into a vector, or packs one. Sixteen 4-bit
integers become sixteen `f16` values with one instruction.
@notes
- On macOS 26, [tensors](#i-tensor-inline) of 4-bit elements are the only way to
  hand such data to the hardware without unpacking it in the kernel.
- The GPU compiler for macOS 26.6 rejects these instructions, even from a kernel
  that is otherwise written for it.
@end
