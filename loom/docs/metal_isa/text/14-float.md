# Floating-point instructions {#float-ops}

The instructions work on `f16` and `f32` values and on vectors of them, element
by element.

Many functions exist twice. `air.sqrt` follows the accuracy of MSL's precise
math; `air.fast_sqrt` is the fast-math version, for `f32` only. MSL picks between
them by the compiler's math mode. Loom picks the fast one if the operation
carries the flag `afn`, which allows an approximate function. For the functions
in this chapter that are not exact, Loom needs that flag.

!table: Accuracy that Apple states for f32, in units of the last place
| Function | Precise | Fast |
|---|---|---|
| add, subtract, multiply, `fma` | correctly rounded | correctly rounded |
| x / y | correctly rounded | 2.5 |
| `sqrt` | correctly rounded | x times `rsqrt(x)` |
| `rsqrt` | correctly rounded | 2 |
| `exp`, `exp2` | 4 | 3 + floor(abs(2x)) |
| `log` | 4 | 3, or an error of 2^-21 for x from 0.5 to 2 |
| `log2` | 4 | 2, or an error of 2^-22 for x from 0.5 to 2 |
| `pow` | 16 | as exp2(y log2 x) |
| `sin`, `cos` | 4 | an error of 2^-13 for x from -pi to pi |
| `tanh` | 5 | as (t - 1) / (t + 1), t = exp(2x) |
| `fmod` | exact | undefined |

@entry float-arith
title: Add, subtract, multiply, divide
air: T fadd T a, b
air: T fsub T a, b
air: T fmul T a, b
air: T fdiv T a, b
msl: `+`, `-`, `*`, `/`
loom: `scalar.addf`, `scalar.subf`, `scalar.mulf`, `scalar.divf`, and the same names in `vector`
types: `f16`, `f32`, `bf16`
examples: msl/float_arith.metal loom/float_arith.loom
---
IEEE arithmetic, rounded to the nearest value. `f32` treats subnormal numbers as
zero.
@notes
- The GPU compiler does not merge a separate `fmul` and `fadd` from AIR into one
  instruction. Write [fma](#i-float-fma) where you mean it.
- `bf16` arithmetic runs at about 2 TFLOP/s, an eighth of `f32`. Convert to `f32`
  or `f16` to compute.
@end

@entry float-fma
title: Multiply and add
air: T @air.fma.T(T a, T b, T c)
msl: `fma`
loom: `scalar.fmaf`, `vector.fmaf`
rate: 14.9 TFLOP/s for `f32`; 16.1 for scalar `f16`; 21.7 for `f16` vectors of two
covers: air.fma
examples: msl/float_fma.metal loom/float_fma.loom
---
Computes *a x b + c* and rounds once. It is the fastest arithmetic outside the
matrix instructions.
@op
result = round(a * b + c)
@end

@entry float-dot
airfrom: both
title: Dot product
air: float @air.dot.v4f32(<4 x float> a, <4 x float> b)
msl: `dot`
loom: `vector.dotf`, as a multiplication and a chain of additions
types: `f16`, `f32`; vectors of 2, 3, 4
covers: air.dot
examples: msl/float_dot.metal loom/float_dot.loom
---
Multiplies two vectors element by element and adds up the products.
@op
result = a[0] * b[0] + a[1] * b[1] + ...
@notes
- The order of the additions is not defined. Loom's chain of additions fixes the
  order, so its result is the same on every system.
@end

@entry float-compare
title: Compare
air: i1 fcmp oeq|one|olt|ole|ogt|oge|ord|uno T a, b
air: i1 @air.all.v4i1(<4 x i1> x)
air: i1 @air.any.v4i1(<4 x i1> x)
msl: `<`, `<=`, `==`, `isnan`, `any`, `all`
loom: `scalar.cmpf`, `vector.cmpf`
covers: air.any air.all
examples: msl/float_compare.metal loom/float_compare.loom
---
Compares two values. A comparison with a NaN is false in the forms that start
with `o`, and true in those that start with `u`. `any` and `all` combine the
elements of a vector of truth values.
@notes
- With fast math the compiler may assume that no value is a NaN, and drop a test
  such as `x != x`.
@end

@entry float-minmax
title: Minimum and maximum
air: T @air.fmin.T(T a, T b)
air: T @air.fmax.T(T a, T b)
air: float @air.fast_fmin.f32(float a, float b)
msl: `fmin`, `fmax`, `min`, `max`
loom: `scalar.minnumf`, `scalar.maxnumf`, `scalar.minimumf`, `scalar.maximumf`
covers: air.(fast_)?fmin air.(fast_)?fmax
examples: msl/float_minmax.metal loom/float_minmax.loom
---
The smaller or larger of two values. If one is a NaN, the result is the other.
@notes
- -0 and +0 count as equal, so either may be returned. Loom adds instructions to
  order them, unless the operation carries the flags `nnan` and `nsz`.
@end

@entry float-minmax3
title: Minimum, median and maximum of three
air: T @air.fmin3.T(T a, T b, T c)
air: T @air.fmedian3.T(T a, T b, T c)
air: T @air.fmax3.T(T a, T b, T c)
msl: `fmin3`, `fmedian3`, `fmax3`
covers: air.(fast_)?(fmin3|fmedian3|fmax3)
examples: msl/float_minmax3.metal
---
The smallest, middle or largest of three values. NaN inputs are ignored.
@end

@entry float-clamp
airfrom: both
title: Clamp and saturate
air: T @air.clamp.T(T x, T low, T high)
air: T @air.saturate.T(T x)
msl: `clamp`, `saturate`
loom: `scalar.clampf`, as compare and select
covers: air.(fast_)?clamp air.(fast_)?saturate
examples: msl/float_clamp.metal loom/float_clamp.loom
---
`clamp` limits a value to a range; `saturate` to 0 to 1.
@op
clamp    = min(max(x, low), high)
saturate = min(max(x, 0), 1)
@end

@entry float-abs
airfrom: both
title: Absolute value and sign
air: T @air.fabs.T(T x)
air: T @air.sign.T(T x)
msl: `fabs`, `abs`, `sign`
loom: `scalar.absf`, `scalar.signf`, `vector.absf`
covers: air.(fast_)?fabs air.sign
examples: msl/float_abs_sign.metal loom/float_abs_sign.loom
---
`fabs` clears the sign. `sign` returns 1, -1, or the zero that it was given, and
0 for a NaN.
@notes
- There is no `fabs` for `bf16`. Clear the top bit of the 16-bit integer instead.
@end

@entry float-round
title: Round to an integer
air: T @air.floor.T(T x)
air: T @air.ceil.T(T x)
air: T @air.trunc.T(T x)
air: T @air.rint.T(T x)
air: T @air.round.T(T x)
msl: `floor`, `ceil`, `trunc`, `rint`, `round`
loom: `scalar.floorf`, `scalar.ceilf`, `scalar.truncf`, `scalar.roundevenf`, `scalar.roundf`
covers: air.(fast_)?(floor|ceil|trunc|rint|round)
examples: msl/float_round.metal loom/float_round.loom
---
Returns an integer as a floating-point value.
@op
floor: down        ceil: up        trunc: toward zero
rint:  to nearest, halves to even
round: to nearest, halves away from zero
@end

@entry float-fmod
title: Remainder and fraction
air: T @air.fmod.T(T a, T b)
air: T @air.fract.T(T x)
msl: `fmod`, `fract`
loom: `scalar.remf`, `vector.remf`
covers: air.(fast_)?fmod air.(fast_)?fract
examples: msl/float_fmod.metal loom/float_fmod.loom
---
`fmod` is the remainder of a division, with the sign of *a*. `fract` is the part
of *x* above its floor, always less than 1.
@op
fmod  = a - b * trunc(a / b)
fract = x - floor(x)
@notes
- `fast_fmod` has no stated accuracy. Use the precise form if the quotient can be
  large.
- `air.fmod.f16` returns 0 where the result should be -0. Loom computes the
  remainder of narrow types in `f32`, where it is exact.
@end

@entry float-exponent
airfrom: msl
title: Exponent and neighbors
air: T @air.ldexp.T(T x, i32 e)
air: T @air.frexp.T(T x, i32* e)
air: i32 @air.ilogb.T(T x)
air: T @air.nextafter.T(T x, T y)
msl: `ldexp`, `frexp`, `ilogb`, `nextafter`
loom: `scalar.ldexpf`, `scalar.frexpf`, as integer operations
covers: air.(fast_)?ldexp air.frexp air.ilogb air.nextafter
examples: msl/float_exponent.metal loom/float_exponent.loom
---
`ldexp` multiplies by a power of two, `frexp` splits a value into mantissa and
exponent, `ilogb` returns the exponent, and `nextafter` the next value toward
*y*.
@op
ldexp = x * 2^e
x     = frexp(x, &e) * 2^e,   0.5 <= abs(mantissa) < 1
@end

@entry float-mix
title: Mix
air: T @air.mix.T(T x, T y, T a)
msl: `mix`
covers: air.mix
examples: msl/float_mix.metal
---
Interpolates between two values.
@op
result = x + (y - x) * a
@end

@entry float-sqrt
title: Square root
air: T @air.sqrt.T(T x)
air: T @air.rsqrt.T(T x)
air: float @air.fast_sqrt.f32(float x)
air: float @air.fast_rsqrt.f32(float x)
msl: `sqrt`, `rsqrt`, `precise::sqrt`, `fast::sqrt`
loom: `scalar.sqrtf`, `scalar.rsqrtf`, `vector.sqrtf`, `vector.rsqrtf`
covers: air.(fast_)?sqrt air.(fast_)?rsqrt
examples: msl/float_sqrt.metal loom/float_sqrt.loom
---
The square root, and one divided by the square root.
@notes
- `air.sqrt.f32` is correctly rounded for every normal input. `air.fast_sqrt.f32`
  differs in 0.03% of them, by at most 1.8 units of the last place.
- Without `afn`, Loom computes `rsqrt` as 1 divided by `sqrt`.
@end

@entry float-exp
title: Exponential
air: T @air.exp.T(T x)
air: T @air.exp2.T(T x)
air: T @air.exp10.T(T x)
air: float @air.fast_exp.f32(float x)
msl: `exp`, `exp2`, `exp10`
loom: `scalar.expf<afn>`, `scalar.exp2f`, and the same names in `vector`
covers: air.(fast_)?exp air.(fast_)?exp2 air.(fast_)?exp10
examples: msl/float_exp.metal loom/float_exp.loom
---
*e*, 2 or 10 to the power of *x*.
@notes
- `fast_exp` loses accuracy as *x* grows; see the table above.
- Loom has no operation for `exp10`.
@end

@entry float-log
title: Logarithm
air: T @air.log.T(T x)
air: T @air.log2.T(T x)
air: T @air.log10.T(T x)
air: float @air.fast_log.f32(float x)
msl: `log`, `log2`, `log10`
loom: `scalar.logf<afn>`, `scalar.log2f<afn>`, `scalar.log10f<afn>`, `scalar.log1pf<afn>`, and the same names in `vector`
covers: air.(fast_)?log air.(fast_)?log2 air.(fast_)?log10
examples: msl/float_log.metal loom/float_log.loom
---
The logarithm of *x* to base *e*, 2 or 10. The fast versions are undefined for
negative numbers.
@notes
- Loom's `log1pf`, the logarithm of 1 + *x*, is built from `log`.
@end

@entry float-pow
title: Power
air: T @air.pow.T(T x, T y)
air: T @air.powr.T(T x, T y)
air: float @air.fast_pow.f32(float x, float y)
msl: `pow`, `powr`
loom: `scalar.powf<afn>`
covers: air.(fast_)?pow air.(fast_)?powr
examples: msl/float_pow.metal loom/float_pow.loom
---
*x* to the power of *y*. `powr` requires that *x* is not negative.
@notes
- The fast versions are undefined for x = y = 0.
@end

@entry float-trig
title: Sine, cosine, tangent
air: T @air.sin.T(T x)
air: T @air.cos.T(T x)
air: T @air.tan.T(T x)
air: T @air.sincos.T(T x, T* cosine)
air: T @air.sinpi.T(T x)
msl: `sin`, `cos`, `tan`, `sincos`, `sinpi`, `cospi`, `tanpi`
loom: `scalar.sinf<afn>`, `scalar.cosf<afn>`, `scalar.tanf<afn>`
rate: 1.3 x 10^12 per second for `sinpi`
covers: air.(fast_)?(sin|cos|tan|sincos|sinpi|cospi|tanpi)
examples: msl/float_trig.metal loom/float_trig.loom
---
Trigonometric functions of an angle in radians. The versions that end in `pi`
take the angle in half turns: `sinpi(x)` is the sine of pi times *x*.
@notes
- The fast versions are accurate to about 2^-13 only, and only for angles from
  -pi to pi. Reduce larger angles first. That is not enough for the rotary
  position embedding of a model with a long context; Loom's `scalar.sinturnsf`
  uses a polynomial.
- The fast sine of a NaN or an infinity is 0.
@end

@entry float-atrig
title: Inverse trigonometric functions
air: T @air.asin.T(T x)
air: T @air.acos.T(T x)
air: T @air.atan.T(T x)
air: T @air.atan2.T(T y, T x)
msl: `asin`, `acos`, `atan`, `atan2`
covers: air.(fast_)?(asin|acos|atan|atan2)
examples: msl/float_atrig.metal
---
The angle, in radians, of a given sine, cosine or tangent. `atan2` uses the signs
of both arguments to pick the quadrant.
@end

@entry float-hyperbolic
title: Hyperbolic functions
air: T @air.sinh.T(T x)
air: T @air.cosh.T(T x)
air: T @air.tanh.T(T x)
air: T @air.asinh.T(T x)
msl: `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`
loom: `scalar.tanhf<afn>`, `vector.tanhf<afn>`
covers: air.(fast_)?(sinh|cosh|tanh|asinh|acosh|atanh)
examples: msl/float_hyperbolic.metal loom/float_hyperbolic.loom
---
Hyperbolic functions and their inverses. Loom has the inverses as well, as
polynomials.
@end
