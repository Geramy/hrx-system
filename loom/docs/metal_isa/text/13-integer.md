# Integer instructions {#integer-ops}

Unless an entry says otherwise, the instructions work on 8, 16, 32 and 64-bit
integers and on vectors of them, element by element. AIR integers have no sign;
where it matters, the name contains `.s` for signed or `.u` for unsigned.

@entry int-arith
title: Add, subtract, multiply
air: T add T a, b
air: T sub T a, b
air: T mul T a, b
msl: `+`, `-`, `*`
loom: `scalar.addi`, `scalar.subi`, `scalar.muli`, and the same names in `vector` and `index`
examples: msl/int_arith.metal loom/int_arith.loom
---
Arithmetic modulo 2^n.
@notes
- 64-bit arithmetic is made of several 32-bit instructions. Use 32-bit indices
  where they suffice.
@end

@entry int-div
title: Divide and remainder
air: T sdiv T a, b
air: T udiv T a, b
air: T srem T a, b
air: T urem T a, b
msl: `/`, `%`
loom: `scalar.divsi`, `scalar.divui`, `scalar.remsi`, `scalar.remui`, `index.div`, `index.rem`
examples: msl/int_div.metal loom/int_div.loom
---
Division rounds toward zero. The remainder has the sign of the dividend. Division
by zero gives an undefined result.
@notes
- Division is slow unless the divisor is a constant, which the compiler turns
  into a multiplication or a shift.
@end

@entry int-logic
title: Logic and shifts
air: T and T a, b
air: T or T a, b
air: T xor T a, b
air: T shl T a, n
air: T lshr T a, n
air: T ashr T a, n
msl: `&`, `|`, `^`, `~`, `<<`, `>>`
loom: `scalar.andi`, `scalar.ori`, `scalar.xori`, `scalar.shli`, `scalar.shrsi`, `scalar.shrui`
examples: msl/int_logic.metal loom/int_logic.loom
---
Bitwise logic, and shifts by *n* bits. `lshr` fills with zeros, `ashr` with the
sign.
@notes
- MSL uses the shift count modulo the width of the type, and adds an `and` to do
  so. In AIR, a count outside the width gives an undefined result.
@end

@entry compare-select
title: Compare and select
air: i1 icmp eq|ne|slt|sle|sgt|sge|ult|ule|ugt|uge T a, b
air: T select i1 c, T a, T b
msl: `==`, `!=`, `<`, `<=`, `>`, `>=`, `?:`, `select`
loom: `scalar.cmpi`, `scalar.select`, `vector.cmpi`, `vector.select`
types: Integers and vectors; `select` also takes floating point
examples: msl/compare_select.metal loom/compare_select.loom
---
Compares two values, and picks one of two values without a branch.
@op
result = c ? a : b
@notes
- Both values are computed whatever the condition. Prefer a branch only if it
  skips much work and most SIMD-groups agree on it.
- MSL's `select(a, b, c)` has its arguments in the other order: it returns *b*
  when *c* is true.
@end

@entry int-minmax
title: Minimum and maximum
air: T @air.min.s.T(T a, T b)
air: T @air.max.u.T(T a, T b)
msl: `min`, `max`
loom: `scalar.minsi`, `scalar.maxsi`, `scalar.minui`, `scalar.maxui`, and the same names in `vector`
covers: air.min air.max
examples: msl/int_minmax.metal loom/int_minmax.loom
---
The smaller or larger of two integers.
@end

@entry int-minmax3
title: Minimum, median and maximum of three
air: T @air.min3.s.T(T a, T b, T c)
air: T @air.median3.s.T(T a, T b, T c)
air: T @air.max3.s.T(T a, T b, T c)
msl: `min3`, `median3`, `max3`
covers: air.min3 air.median3 air.max3
examples: msl/int_minmax3.metal
---
The smallest, middle or largest of three integers.
@end

@entry int-clamp
title: Clamp
air: T @air.clamp.s.T(T x, T low, T high)
msl: `clamp`
covers: air.clamp
examples: msl/int_clamp.metal
---
Limits a value to a range.
@op
result = min(max(x, low), high)
@notes
- The result is undefined if *low* is larger than *high*.
- In Loom, write a maximum followed by a minimum.
@end

@entry int-abs
title: Absolute value and difference
air: T @air.abs.s.T(T x)
air: T @air.abs_diff.s.T(T a, T b)
msl: `abs`, `absdiff`
loom: `scalar.absi`
covers: air.abs air.abs_diff
examples: msl/int_abs.metal loom/int_abs.loom
---
`abs` drops the sign. `abs_diff` returns the distance of two values, which is
right even where *a - b* overflows.
@end

@entry int-saturate
title: Saturating add and subtract
air: T @air.add_sat.s.T(T a, T b)
air: T @air.sub_sat.s.T(T a, T b)
msl: `addsat`, `subsat`
covers: air.add_sat air.sub_sat
examples: msl/int_saturate.metal
---
Adds or subtracts, and stops at the end of the range where ordinary arithmetic
would wrap around.
@end

@entry int-hadd
title: Average
air: T @air.hadd.u.T(T a, T b)
air: T @air.rhadd.u.T(T a, T b)
msl: `hadd`, `rhadd`
covers: air.hadd air.rhadd
examples: msl/int_hadd.metal
---
The average of two values, rounded down or up, without overflow in between.
@op
hadd  = (a + b) >> 1
rhadd = (a + b + 1) >> 1
@end

@entry int-mulhi
title: High half of a product
air: T @air.mul_hi.u.T(T a, T b)
msl: `mulhi`
covers: air.mul_hi
examples: msl/int_mulhi.metal
---
The upper half of the double-width product. Its main use is division by a
constant.
@op
result = (wide(a) * wide(b)) >> width(T)
@notes
- Loom uses this instruction for wide multiplication and for division by
  constants; it has no operation of its own.
@end

@entry int-mad
title: Multiply high and add, multiply and add with saturation
air: T @air.mad_hi.s.T(T a, T b, T c)
air: T @air.mad_sat.s.T(T a, T b, T c)
msl: `madhi`, `madsat`
covers: air.mad_hi air.mad_sat
examples: msl/int_mad.metal
---
`mad_hi` adds to the high half of a product. `mad_sat` computes *a x b + c* and
stops at the end of the range.
@end

@entry int-mul24
title: 24-bit multiply
air: i32 @air.mul24.u.i32(i32 a, i32 b)
air: i32 @air.mad24.u.i32(i32 a, i32 b, i32 c)
msl: `mul24`, `mad24`
types: `i32`, `u32`
covers: air.mul24 air.mad24
examples: msl/int_mul24.metal
---
Multiplies values that fit into 24 bits. Larger inputs give an undefined result.
@end

@entry int-bitcount
title: Count bits
air: T @air.clz.T(T x, i1 zero_is_undefined)
air: T @air.ctz.T(T x, i1 zero_is_undefined)
air: T @air.popcount.T(T x)
msl: `clz`, `ctz`, `popcount`
loom: `scalar.ctlzi`, `scalar.cttzi`, `scalar.ctpopi`
covers: air.clz air.ctz air.popcount
examples: msl/int_bitcount.metal loom/int_bitcount.loom
---
Counts the zeros at the top, the zeros at the bottom, or the ones. With the flag
set to false, `clz` and `ctz` of zero return the width of the type.
@end

@entry int-reverse
title: Reverse bits
air: T @air.reverse_bits.T(T x)
msl: `reverse_bits`
covers: air.reverse_bits
examples: msl/int_reverse.metal
---
Bit 0 of the result is the highest bit of *x*, and so on.
@end

@entry int-rotate
airfrom: both
title: Rotate
air: T @air.rotate.T(T x, T n)
msl: `rotate`
loom: `scalar.rotli`, `scalar.rotri`, as two shifts
covers: air.rotate
examples: msl/int_rotate.metal loom/int_rotate.loom
---
Shifts left; the bits that leave at the top come back at the bottom.
@op
result = (x << n) | (x >> (width - n))
@end

@entry int-bitfield
airfrom: both
title: Extract and insert bits
air: T @air.extract_bits.u.T(T x, i32 offset, i32 bits)
air: T @air.insert_bits.u.T(T base, T value, i32 offset, i32 bits)
msl: `extract_bits`, `insert_bits`
loom: `scalar.bitfield.extractu`, `scalar.bitfield.extracts`, `vector.bitunpacku`, as shifts and masks
covers: air.extract_bits air.insert_bits
examples: msl/int_bitfield.metal loom/int_bitfield.loom loom/bitunpack.loom
---
Reads or replaces a group of neighboring bits. This is how a kernel reads 4-bit
weights.
@op
extract_bits = (x >> offset) & ((1 << bits) - 1)      // .s repeats the top bit
@notes
- The result is undefined if *offset + bits* exceeds the width.
@end

@entry int-interleave
title: Interleave bits
air: i32 @air.interleave.i32(<2 x i16> v)
air: <2 x i16> @air.deinterleave.i32(i32 x)
msl: `interleave`, `deinterleave`
types: 16, 32 and 64-bit results from two values of half the width
since: MSL 4.1, macOS 27
covers: air.interleave air.deinterleave
examples: msl/int_interleave.metal
---
`interleave` takes the even bits of the result from the first value and the odd
bits from the second, which turns a two-dimensional position into a Morton code.
`deinterleave` is the inverse.
@end
