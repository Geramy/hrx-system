# SIMD-group instructions {#simd-ops}

These instructions let the lanes of a SIMD-group exchange or combine values
without memory. They need MSL 2.1 or later and an Apple6 or Apple7 GPU, which all
systems that Loom supports have.

!figure shuffles: How lanes exchange values. A question mark is undefined

The value types are `i8`, `i16`, `i32`, `f16` and `f32`, and vectors of them.
There are no versions for 64-bit integers or `bf16`.

Inactive lanes do not take part. Reading the value of an inactive lane gives an
undefined result.

@entry simd-broadcast
title: Broadcast
air: T @air.simd_broadcast.T(T x, i16 lane)
air: T @air.simd_broadcast_first.T(T x)
msl: `simd_broadcast`, `simd_broadcast_first`
loom: `kernel.subgroup.broadcast`, `kernel.subgroup.broadcast.first`
rate: 3.2 x 10^12 per second for `simd_broadcast`, five times as many as shuffles
covers: air.simd_broadcast air.simd_broadcast_first
examples: msl/simd_broadcast.metal loom/subgroup_broadcast.loom
---
Gives all lanes the value of one lane, or of the first active lane.
@op
simd_broadcast:       result = x[lane]
simd_broadcast_first: result = x[lowest active lane]
@notes
- The lane number must be the same for all lanes. Use
  [simd_shuffle](#i-simd-shuffle) if it varies.
- Loom emits a shuffle for `kernel.subgroup.broadcast`.
@end

@entry simd-shuffle
title: Shuffle
air: T @air.simd_shuffle.T(T x, i16 lane)
msl: `simd_shuffle`
loom: `kernel.subgroup.shuffle<index>`
rate: 0.66 x 10^12 per second, an eleventh of the rate of `fma`
covers: air.simd_shuffle
examples: msl/simd_shuffle.metal loom/subgroup_shuffle.loom
---
Each lane names the lane whose value it wants.
@op
result[i] = x[lane[i]]
@notes
- The result is undefined if the lane is not active.
@end

@entry simd-shuffle-updown
title: Shuffle up and down
air: T @air.simd_shuffle_up.T(T x, i16 delta)
air: T @air.simd_shuffle_down.T(T x, i16 delta)
msl: `simd_shuffle_up`, `simd_shuffle_down`
loom: `kernel.subgroup.shuffle<up>`, `kernel.subgroup.shuffle<down>`
covers: air.simd_shuffle_up air.simd_shuffle_down
examples: msl/simd_shuffle_updown.metal loom/subgroup_shuffle_updown.loom
---
Moves values by a number of lanes, upward or downward.
@op
simd_shuffle_up:   result[i] = x[i - delta]
simd_shuffle_down: result[i] = x[i + delta]
@notes
- `delta` must be the same for all lanes. Lanes that would read past the end get
  an undefined value.
@end

@entry simd-shuffle-rotate
title: Rotate
air: T @air.simd_shuffle_rotate_up.T(T x, i16 delta)
air: T @air.simd_shuffle_rotate_down.T(T x, i16 delta)
msl: `simd_shuffle_rotate_up`, `simd_shuffle_rotate_down`
since: MSL 2.1
covers: air.simd_shuffle_rotate_up air.simd_shuffle_rotate_down
examples: msl/simd_shuffle_rotate.metal
---
As [shuffle up and down](#i-simd-shuffle-updown), but the values that leave at
one end come back at the other.
@op
result[i] = x[(i - delta) % 32]     // up
result[i] = x[(i + delta) % 32]     // down
@notes
- `delta` must be the same for all lanes.
@end

@entry simd-shuffle-fill
title: Shuffle and fill
air: T @air.simd_shuffle_and_fill_up.T(T x, T fill, i16 delta, i16 modulo)
air: T @air.simd_shuffle_and_fill_down.T(T x, T fill, i16 delta, i16 modulo)
msl: `simd_shuffle_and_fill_up`, `simd_shuffle_and_fill_down`
since: MSL 2.4; Apple7
covers: air.simd_shuffle_and_fill_up air.simd_shuffle_and_fill_down
examples: msl/simd_shuffle_fill.metal
---
As [shuffle up and down](#i-simd-shuffle-updown), but the lanes that would read
past the end read from *fill*. This slides a window along a row that is wider
than a SIMD-group.
@op
down: result[i] = i + delta < 32 ? x[i + delta] : fill[i + delta - 32]
up:   result[i] = i >= delta     ? x[i - delta] : fill[i - delta + 32]
@notes
- `modulo` is 2, 4, 8, 16 or 32. The instruction works on each group of that many
  lanes by itself.
- `delta` must be the same for all lanes.
@end

@entry simd-shuffle-xor
title: Shuffle by exclusive or
air: T @air.simd_shuffle_xor.T(T x, i16 mask)
msl: `simd_shuffle_xor`
loom: `kernel.subgroup.shuffle<xor>`
rate: 3.0 x 10^12 per second, 4.6 times as many as shuffles
covers: air.simd_shuffle_xor
examples: msl/simd_shuffle_xor.metal loom/subgroup_shuffle_xor.loom
---
Exchanges values between pairs of lanes: the two lanes whose numbers differ in
the bits of the mask trade values.
@op
result[i] = x[i xor mask]
@notes
- `mask` must be the same for all lanes.
@end

@entry simd-sum
title: Sum and product
air: T @air.simd_sum.T(T x)
air: T @air.simd_product.T(T x)
msl: `simd_sum`, `simd_product`
loom: `kernel.subgroup.reduce<addf>`, `kernel.subgroup.reduce<addi>`, `kernel.subgroup.reduce<mulf>`, `kernel.subgroup.reduce<muli>`
since: Apple7
covers: air.simd_sum air.simd_product
examples: msl/simd_sum.metal loom/subgroup_reduce.loom
---
Adds or multiplies the values of all active lanes. All of them get the result.
@op
result = x[0] + x[1] + ... + x[31]
@notes
- The order is not defined, so the sum of floating-point values may differ in the
  last bits from a sum computed in lane order.
- Loom builds sums of `bf16` and 64-bit integers from shuffles.
- Sums and products of `f32` treat subnormal numbers as zero. Loom rejects them if
  the operation asks to preserve subnormal numbers.
@end

@entry simd-minmax
title: Minimum and maximum
air: T @air.simd_min.T(T x)
air: T @air.simd_max.T(T x)
msl: `simd_min`, `simd_max`
loom: `kernel.subgroup.reduce<minnumf>`, `kernel.subgroup.reduce<maxnumf>`, `kernel.subgroup.reduce<minsi>`, and others
since: Apple7
covers: air.simd_min air.simd_max
examples: msl/simd_minmax.metal loom/subgroup_minmax.loom
---
The smallest or largest value of all active lanes. Names for integers contain
`.s` or `.u`.
@end

@entry simd-bitwise
title: And, or, xor
air: i32 @air.simd_and.u.i32(i32 x)
air: i32 @air.simd_or.u.i32(i32 x)
air: i32 @air.simd_xor.u.i32(i32 x)
msl: `simd_and`, `simd_or`, `simd_xor`
loom: `kernel.subgroup.reduce<andi>`, `kernel.subgroup.reduce<ori>`, `kernel.subgroup.reduce<xori>`
types: 8, 16 and 32-bit integers
since: Apple7
covers: air.simd_and air.simd_or air.simd_xor
examples: msl/simd_bitwise.metal loom/subgroup_bitwise.loom
---
Combines the bits of all active lanes.
@end

@entry simd-prefix
title: Prefix sum and product
air: T @air.simd_prefix_inclusive_sum.T(T x)
air: T @air.simd_prefix_exclusive_sum.T(T x)
air: T @air.simd_prefix_inclusive_product.T(T x)
air: T @air.simd_prefix_exclusive_product.T(T x)
msl: `simd_prefix_inclusive_sum`, `simd_prefix_exclusive_sum`, `simd_prefix_inclusive_product`, `simd_prefix_exclusive_product`
loom: `kernel.subgroup.scan<addi>`, `kernel.subgroup.scan<addf>`
since: Apple7
covers: air.simd_prefix_.*
examples: msl/simd_prefix.metal loom/subgroup_scan.loom
---
Each lane gets the sum or product of the lanes below it: with its own value, or
without it.
@op
inclusive: result[i] = x[0] + ... + x[i]
exclusive: result[i] = x[0] + ... + x[i - 1],   result[0] = 0, or 1 for a product
@notes
- There is no prefix minimum or maximum. Loom builds these, and the products,
  from shuffles.
@end

@entry simd-ballot
title: Votes
air: i64 @air.simd_ballot.i64(i1 x)
air: i64 @air.simd_active_threads_mask.i64()
air: i1 @air.simd_any(i1 x)
air: i1 @air.simd_all(i1 x)
air: i1 @air.simd_is_first()
msl: `simd_ballot`, `simd_active_threads_mask`, `simd_any`, `simd_all`, `simd_is_first`
loom: `kernel.subgroup.vote.ballot`, `kernel.subgroup.vote.any`, `kernel.subgroup.vote.all`
covers: air.simd_ballot air.simd_active_threads_mask air.simd_any air.simd_all air.simd_is_first air.simd_vote_any air.simd_vote_all
examples: msl/simd_ballot.metal loom/subgroup_vote.loom
---
Collects one truth value from each lane. `simd_ballot` returns a mask with a bit
for each lane; `simd_any` and `simd_all` tell if any or all values are true.
@op
simd_ballot = bit i is set if lane i is active and x[i]
simd_any    = simd_ballot(x) != 0
simd_all    = simd_ballot(x) == simd_active_threads_mask()
@end

@entry quad-shuffle
title: Quad-group shuffles
air: T @air.quad_broadcast.T(T x, i16 lane)
air: T @air.quad_shuffle_xor.T(T x, i16 mask)
msl: `quad_broadcast`, `quad_shuffle`, `quad_shuffle_up`, `quad_shuffle_down`, `quad_shuffle_xor`, `quad_shuffle_rotate_up`, `quad_shuffle_and_fill_down`, and others
covers: air.quad_broadcast.* air.quad_shuffle.*
examples: msl/quad_shuffle.metal
---
A quad-group is four lanes of a SIMD-group. The instructions work as their
SIMD-group versions do, within each four.
@end

@entry quad-reduce
title: Quad-group reductions and votes
air: T @air.quad_sum.T(T x)
air: i1 @air.quad_any(i1 x)
msl: `quad_sum`, `quad_product`, `quad_min`, `quad_max`, `quad_and`, `quad_or`, `quad_xor`, `quad_prefix_inclusive_sum`, `quad_any`, `quad_all`, `quad_ballot`, and others
covers: air.quad_(sum|product|min|max|and|or|xor|any|all|ballot|is_first|active_threads_mask|vote_any|vote_all|prefix_.*)
examples: msl/quad_reduce.metal
---
As the SIMD-group versions, over the four lanes of a quad-group.
@end
