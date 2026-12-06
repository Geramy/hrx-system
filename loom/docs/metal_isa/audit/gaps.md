# Gaps between Apple's instructions and Loom

Apple ships these instructions and Loom, at revision baa0145dbf, does not use them
fully. The numbers give the order of expected value for the Qwen4 kernels, over
all three sections. `status.md` lists every instruction; this page lists only the
gaps that matter.

*Measured* numbers come from the beads named. *Derived* numbers show their
arithmetic. A gain of "unknown" needs the named probe. Counts of sites are static:
lines in the package `pkg_metal_hq1`, whether or not a kernel is hot.

In the table, *identical* says whether the result stays the same bit for bit.

| # | Gap | Kind | Identical | Expected gain |
|---|---|---|---|---|
| 1 | `f32` and mixed inputs of the 16x16x16 instruction | done | no for `f32`, yes for `f16` x `bf16` | 45 TFLOP/s in place of 12.3 (measured) |
| 2 | Dispatches encoded by the GPU | compiler and runtime | yes | at most 7.6% of an MTP step (derived) |
| 3 | 16x16x16 as a shape of its own | emulated | yes, expected | unknown; large per site, few hot sites |
| 4 | Transpose flags | compiler | yes (measured) | one 4 KB copy per workgroup |
| 5 | `bf16` rounding in one instruction | refuted | no | none: wrong results (measured) |
| 6 | 16-bit sums | refuted | no | none: no faster (measured) |
| 7 | `maxnumf` without `nnan` and `nsz` | partly built, not recommended | only without NaN and -0 | 0.1% of prefill (derived) |
| 8 | 4-bit tensors | compiler and runtime | no | 34.6 TFLOP/s (measured), below `bf16`; none for GGUF blocks |
| 9 | `simd_broadcast` and clustered XOR | built | yes | none expected in prefill of `pkg_metal_st1` |
| 10 | `sinpi` and `cospi` | emulated | no | small; error 2^-23.2 (measured) |
| 11 | Unsigned 8-bit matrix inputs | compiler | yes | none for Qwen4 |
| 12 | 8-bit matrix instruction | no kernel uses it | no | negative so far (measured) |
| 13 | Operations that Loom rejects | compiler | - | none for Qwen4 |
| 14 | Small emulations with a native form | emulated | mostly | none for Qwen4 |
| 15 | Instructions of macOS 27 | compiler | yes | unknown; needs the system |

## Missing in the compiler

### 1. `f32` and mixed inputs of the 16x16x16 instruction

- **Apple:** all nine pairs of `f16`, `bf16` and `f32` inputs. The tensor library
  uses them with `f32` sums.
- **Loom:** all pairs of `f16`, `bf16` and `tf32` (`arch/metal/records/matrix.c`).
- **Replaces:** the 8x8 instruction in the recurrence of the GDN prefill kernel
  (`gdn_chunk.loom`, 118 sites).
- **State:** in the compiler since baa0145dbf (bd-28z.8.23.8). No kernel uses it.
- **Catch, measured:** the hardware truncates `f32` inputs to 11 significant bits.
  The compiler therefore asks for an explicit `tf32` type and leaves plain `f32` on
  the 8x8 instruction. This changes results, so it fits only where 11 bits are
  enough, or with each input split in two.
- **Rate, measured** (two rounds of `f32top/rate_20261206-100231`, 171.8 GFLOP per
  launch): `f32` x `f32` 3749 and 3846 us, `f16` x `f16` 3638 and 3747 us, so
  about 45 and 47 TFLOP/s in that benchmark. The 8x8 instruction: 12.3 TFLOP/s.

### 2. Dispatches encoded by the GPU

- **Apple:** `air.*_compute_command` write an indirect command buffer from a
  kernel. The Metal 4 host objects record with less work on the CPU.
- **Loom:** the runtime encodes every dispatch on the host with Metal 3 objects
  (`runtime/src/iree/hal/driver/metal/recording.m`). Its only indirect form is
  `dispatchThreadgroupsWithIndirectBuffer` (`recording.m:507`).
- **Replaces:** host round trips between the steps of decoding.
- **Gain:** the GPU was idle 1.10 ms of a 14.38 ms MTP step (measured,
  bd-28z.8.23.7, hs3). Derived upper bound: 1.10 / 14.38 = 7.6%.
- **Belongs to** bd-28z.8.23.7, which already works on these round trips.

### 4. Transpose flags

- **Apple:** the 16x16x16 instruction takes a transpose flag for each input.
- **Loom:** both flags are always false (`air_kernel.c:3377`), and `vector.mma` has
  no way to ask.
- **Replaces:** a second, transposed copy of K in threadgroup memory (4 KB each
  for K and Q per workgroup) in the planned GDN kernel (bd-28z.8.23.8, 17:59).
- **Identical:** yes. Both flags transpose, 256 of 256 elements in every type tried
  (probe 1).

### 6. 16-bit sums

- **Apple:** the GPU compiler accepts `f16` and `bf16` sums for all input pairs.
  Apple's library does not use them.
- **Loom:** widens the sum to `f32` before the instruction and narrows it after.
- **Replaces:** two conversions per call, and half of the registers that hold the
  sums. Registers may matter: four 32x32 tiles per SIMD-group ran at 12 TFLOP/s
  against 37 for one (measured, bd-28z.8.7.7).
- **Catch:** every step rounds to 16 bits, so long sums lose accuracy.
- **Measured:** the same layout and rate as `f32` sums: 66.20 and 66.19 TFLOP/s for
  `bf16` inputs. Only the registers could still pay.

### 8. 4-bit tensors

- **Apple:** `matmul2d` multiplies `half`, `bfloat` or `int8` by `int4b_format`,
  from macOS 26.4. An MSL kernel for macOS 26.4 compiles to a function that the
  library of macOS 26.6 contains.
- **Correction:** earlier beads say that no quantized form exists before macOS 27.
  That holds for `pack` and `unpack`, not for 4-bit tensors.
- **Catch:** the tensor must be made by the host, with rows that start at multiples
  of 128 bytes, and it holds plain integers. A GGUF block has a scale for every 32
  or fewer elements of a row, so each block needs its own rescaling. That step
  already made the 8-bit instruction slower than `bf16` (gap 12).
- **Measured:** 34.6 TFLOP/s with exact results, half the rate of `bf16` in registers
  (probe 5).

### 11. Unsigned 8-bit matrix inputs

- **Apple:** `u8` on either side. **Loom:** `i8` only; `vector.mma` carries no sign.
- **Measured:** exact, at the rate of signed bytes. Forms ending in `_saturate`
  saturate the sum; all others wrap.
- Qwen4's 8-bit weights are signed, so nothing uses it. Deferred in bd-28z.8.21.19.

### 13. Operations that Loom rejects

| Rejected | Diagnostic | Native form |
|---|---|---|
| `log10f`, `asinf`, `acosf`, `atanf`, `atan2f`, `sinhf`, `coshf`, `remf` | LOWERING/036 | `air.log10` and so on, `air.fmod` |
| `vector.powf<afn>` (the scalar form works) | TARGET/001 | `air.fast_pow.v4f32` |
| `expf`, `logf`, `sinf`, `cosf`, `tanf`, `tanhf` without `afn` | LOWERING/036 | the precise forms, within 4 to 6 units of the last place |
| `kernel.workgroup.vote.any` over several SIMD-groups | TARGET/032 | none; needs threadgroup memory |
| `ceildivsi`, `ceildivui`, `floordivsi` | TARGET/001 | none |
| `i64` read-modify-write | TARGET/098 | none, except `min` and `max` without a result |
| `log1pf`, `cbrtf`, `erfcf` | LOWERING/036 | none |
| loop-carried vectors of 32 elements | TARGET/031 | plain values |
| `simd_shuffle_rotate`, `simd_shuffle_and_fill`, quad-group operations, `reverse_bits` | no Loom operation | yes |

None appears in the Qwen4 kernels, except the 32-element vectors, which they split
in halves. Full coverage of the corpus belongs to bd-28z.8.23.6.

### 15. Instructions of macOS 27

`air.unpack.*.pn16i4` turns 16 packed integers of 4 bits into 16 `f16` values. The
GPU compiler for macOS 26.6 refuses it. With it come `f32` addition in threadgroup
memory, waiting on a value, and orderings on atomics. Revisit after an upgrade.

## The compiler supports it, but no kernel uses it

### 7. `maxnumf` without `nnan` and `nsz`

- **Loom:** `maxnumf<nnan|nsz>` is one `air.fmax`. Without the flags, five more
  operations order -0 and +0 (`contracts.py:476-485`).
- **Kernels:** 198 sites of `scalar.maxnumf` and `vector.maxnumf`, none with flags.
- **Identical** where no operand is a NaN and the sign of a zero does not matter.
- **State:** the branch `metal-extremum-quieting-tf32` skips the NaN step where both
  operands are computed. The Metal compiler removes `x * 1.0`, so a signaling NaN can
  still pass. Hot sites: `qsa_attention_prefill` and two others.

### 12. The 8-bit matrix instruction

- It runs at 131.5 x 10^12 operations per second (measured). Only
  `q8_matrix_int8.loom` uses it, and no package does.
- **Refuted for Q8_0:** with the rescaling of every 32-column block it reached 14
  to 28 x 10^12; the `bf16` kernels reach 38 to 56 (measured). Do not retry without
  coarser scales.

## Emulated today, although a native form exists

### 3. 16x16x16 as a shape of its own

- **Apple:** one instruction multiplies 16x16 by 16x16.
- **Loom:** offers the shapes with at least one 32 (`arch/metal/records/matrix.c:52-55`), because
  Apple's header asks for that. The instruction itself does not. A `vector.mma` of
  16x16x16 becomes eight 8x8 instructions and shuffles
  (`lower/matrix_fragment.c`).
- **Kernels:** about 1,020 sites of 16x16x16 on `bf16` and `f16`, in the layout of
  AMD GPUs. The hot prefill kernels were rewritten for the 32x32 tile, so few of
  these sites still run; `route_ba.loom` and `route_rx1.loom` hold 35.
- **Gain:** the emulation ran at 1.2 to 2.2 TFLOP/s in the MoE prefill kernel
  (measured). `matmul2d` with 16x16 results ran at 16 to 25. A kernel keeps some of
  the difference only if its tiles have the native layout: converting from the
  other layout takes shuffles.
- **Belongs to** bd-28z.8.7.2 and bd-28z.8.7.7.

### 5. `bf16` rounding in one instruction

- **Apple:** `fptrunc` or `air.convert.f.bf16.f.f32`. It replaces subnormal results
  by zero.
- **Loom:** about ten integer operations (`air_kernel.c:1379`). It is exact.
- **Kernels:** 906 sites.
- **Gain, derived:** a 32x32 tile holds 32 elements per lane, so rounding costs
  32 x 10 = 320 operations per tile. With an inner size of 2048, the 64 products of
  a tile leave room for 64 x 250 = 16,000 other instructions. 320 / 16,000 = 2%,
  and less if several elements share an instruction.
- **Measured** (probe 4): native 5.70 x 10^12 per second, integer 0.85.
- **State:** tried and dropped (bd-28z.8.23.13). Keep the integer form (61a2236dab).
- **Measured** (device, macOS 26.6): with the native form, the corpus case
  `vector_f32_nonlinear_shape_values`, which narrows results of `exp2` and `tanh`, fails
  in 4 of 4 trials; with the integer form it
  passes them all. The wrong `bf16` values hold the `f16` encoding of the right answer:
  `0x4573` is 5.449 in `f16` where 5.4375 is expected, and `0x362D` is 0.386 where
  0.3867 is expected.
- **Inferred**, from the offline compiler of toolchain 27.2 only: the Metal compiler
  folds the conversion into the function before it. A case written for this fold
  passed on the device with the native form, so the cause is not confirmed.

### 9. `simd_broadcast`

- **Loom:** a general shuffle (`air_kernel.c:3973`), because the lane may vary. A
  broadcast from a constant lane could use `air.simd_broadcast`.
- **Kernels:** 68 sites; hot ones in `route_top10` and `qsa_attention_prefill` only.
- **Measured** (probe 4): broadcast 3.16 x 10^12 per second, XOR 3.01, shuffle 0.66.
- **State:** the branch `metal-native-conversions-tf32` uses it for constant lanes, and
  `air.simd_shuffle_xor` for XOR inside clusters, which `gdn_recur_window_r1w8` does
  four times per token.

### 10. `sinpi` and `cospi`

- **Loom:** `sinturnsf` is a polynomial of about 35 operations. `sinturns(x)` equals
  `sinpi(2x)`.
- **Kernels:** 12 sites, in the rotary position embedding. Its accuracy matters
  there: the fast sine was too coarse.
- **Measured** (probe 6): error 2^-23.19, fast and precise alike, at 1.29 x 10^12 per
  second.

### 14. Small emulations with a native form

| Loom emits | Native | Kernel sites |
|---|---|---|
| `rsqrtf` without `afn`: square root, then a division | `air.rsqrt` | 4 |
| `interleave`, `shuffle`, `transpose`: extract and insert | `shufflevector` | 6 |
| `ctpopi`, `ctlzi`, `cttzi`, `absi` on vectors: per element | vector forms | 0 |
| `rotli`, `rotri`: shifts | `air.rotate` | 0 |
| `bitfield.extract`, `bitfield.insert`, `bitunpack`: shifts | `air.extract_bits`, `air.insert_bits` | 0 |
| `clampf`, `signf`: compare and select | `air.clamp`, `air.sign` | 0 |
| `ldexpf`, `frexpf`: integer operations | `air.ldexp`, `air.frexp` | 0 |
| `asinhf`, `acoshf`, `atanhf`: polynomials | `air.asinh` and so on | 0 |
| products in `subgroup.scan`: shuffles | `air.simd_prefix_*_product` | 0 |

`loom_ops.txt` shows what each Loom operation becomes; `loom_ops.py`
writes it.

Reductions of `bf16`, `i64` and `maximumf`, `f32` minimum and maximum atomics, and
8-bit and 16-bit atomics have no native form. Their emulation belongs to
bd-28z.8.23.5.

## Probes

The probes are in the job directory, `isa_probes`; `PROBES.txt` there gives the
commands in order, and `out` there holds the results.
