# Metal instructions

Loom compiles kernels for Apple GPUs to AIR, the form of LLVM bitcode that macOS
translates to machine code. This page shows which Loom operations reach which
instructions, and what to watch for. It covers `metal:apple10`, the GPU of the
Apple M5 family.

The *Loom Metal Instruction Set Reference* describes every instruction, with
examples. Build it as a PDF on a Mac with Xcode and Chrome:

```shell
python3 loom/docs/metal_isa/build.py \
  --loom-compile=path/to/loom-compile \
  --output=loom-metal-isa.pdf
```

## Matrix instructions

An M5 multiplies matrices in two ways.

| | 16x16x16 | 8x8 |
| --- | --- | --- |
| Hardware | neural accelerator | shader ALUs |
| Targets | `metal:apple10` | all |
| Inputs | `f16`, `bf16`, `tf32`, `i8` | `f16`, `bf16`, `f32` |
| Sums | `f32`, `f16`, `bf16`; `i32` for `i8` | `f32`, `f16`, `bf16` |
| Rate | 66 TFLOP/s for `f16` and `bf16`, 131 trillion operations/s for `i8` | 12 TFLOP/s for `f32` |

`tf32` is `f32` cut to 11 significant bits. A fragment asks for it with the schema
`#encoding.operand<element_format=tf32>`.

Both come from `vector.mma`. The shape of its fragments decides which is used:

| Rows x columns x inner size | Instruction |
| --- | --- |
| 32x32x32, 32x32x16, 32x16x32, 16x32x32, 32x16x16, 16x32x16, 16x16x32 | 16x16x16, two to eight times |
| 16x16x16 | 8x8, eight times, with shuffles |
| 8x8x8 | 8x8 |

The 32x32x32 shape is the fastest. Each lane holds 1/32 of each matrix:

```text
16x16 tile, element e = 0 to 7 of a lane:
  row    = (lane / 2) % 4 + 4 * (lane / 16) + 8 * (e / 4)
  column = 4 * (lane % 2) + 8 * ((lane / 8) % 2) + e % 4

8x8 tile, element e = 0 or 1 of a lane:
  row    = (lane / 2) % 4 + 4 * (lane / 16)
  column = 2 * (lane % 2) + 4 * ((lane / 8) % 2) + e
```

A larger matrix is a grid of 16x16 tiles in row order. A lane holds its eight
elements of the first tile, then those of the second, and so on.

This kernel multiplies two tiles in registers:

```loom
metal.target<apple10> @apple10

kernel.def target(@apple10) @tile() {
  %unit = index.constant 1 : index
  %width = index.constant 32 : index
  kernel.launch.config workgroups(%unit, %unit, %unit) workgroup_size(%width, %unit, %unit) : index
} launch(%a: buffer, %b: buffer, %c: buffer) {
  %origin = index.constant 0 : offset
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %zero = index.constant 0 : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %av = buffer.view %a[%origin] : buffer -> view<32x16xf16>
  %bv = buffer.view %b[%origin] : buffer -> view<32x16xf16>
  %cv = buffer.view %c[%origin] : buffer -> view<32x8xf32>
  %ad = vector.load %av[%lane, %zero] : view<32x16xf16> -> vector<16xf16>
  %bd = vector.load %bv[%lane, %zero] : view<32x16xf16> -> vector<16xf16>
  %cd = vector.load %cv[%lane, %zero] : view<32x8xf32> -> vector<8xf32>
  %lhs = vector.fragment<lhs> %ad shape [%c16, %c32] : vector<16xf16>
  %rhs = vector.fragment<rhs> %bd shape [%c32, %c16] : vector<16xf16>
  %init = vector.fragment<init> %cd shape [%c16, %c16] : vector<8xf32>
  %sum = vector.mma %lhs, %rhs, %init : vector<16xf16>, vector<16xf16>, vector<8xf32>
  vector.store %sum, %cv[%lane, %zero] : vector<8xf32>, view<32x8xf32>
  kernel.return
}
```

## Arithmetic

| Loom | AIR | Notes |
| --- | --- | --- |
| `addf`, `mulf`, `divf` | `fadd`, `fmul`, `fdiv` | `f32` treats subnormal numbers as zero |
| `fmaf` | `air.fma` | not formed from `mulf` and `addf` |
| `sqrtf`, `rsqrtf<afn>` | `air.sqrt`, `air.fast_rsqrt` | |
| `expf<afn>`, `logf<afn>`, `sinf<afn>`, `tanhf<afn>`, ... | `air.fast_exp`, ... | need `afn` |
| `minnumf<nnan\|nsz>` | `air.fmin` | without the flags, five more operations |
| `minsi`, `maxui`, `ctlzi`, `ctpopi` | `air.min.s`, `air.max.u`, `air.clz`, `air.popcount` | |
| `fptrunc` to `bf16` | integer operations | about ten; convert as late as possible |

`bf16` arithmetic goes through `f32` and back, at an eighth of the speed. Use `bf16`
for storage and as input of `vector.mma`.

## Subgroups, barriers and atomics

A subgroup is a SIMD-group and always has 32 lanes.

| Loom | AIR |
| --- | --- |
| `kernel.subgroup.reduce<addf>` and others | `air.simd_sum` and others |
| `kernel.subgroup.scan<addi>` | `air.simd_prefix_inclusive_sum` |
| `kernel.subgroup.shuffle<xor>` and others | `air.simd_shuffle_xor` and others |
| `kernel.subgroup.vote.ballot` | `air.simd_ballot` |
| `kernel.barrier<workgroup>` | `air.wg.barrier` for threadgroup memory |
| `kernel.barrier<global>` | `air.wg.barrier` for device memory |
| `view.atomic.rmw<addi>` | `air.atomic.global.add` |
| `view.atomic.reduce<maxui>` on `i64` | `air.atomic.global.max.u.i64`, without a result |

Reductions of `bf16` and `i64`, `f32` minimum and maximum atomics, and 8-bit and
16-bit atomics take several instructions.

## Pitfalls

- An address that is not a multiple of the stated alignment reads the wrong bytes,
  without an error. Put the real alignment into the view:
  `view<8xi32, align(2)>`.
- Matrix and shuffle instructions need all 32 lanes. Keep them out of branches that
  depend on the lane.
- A kernel must not wait for another workgroup. The GPU can hang for all programs.
- A workgroup has 32,768 bytes of threadgroup memory. Loom places more in device
  memory, which is slower to synchronize.

## Check for new instructions

`loom/docs/metal_isa/inventory.py` lists the instructions of the installed Xcode
toolchain and reports those that Loom does not emit:

```shell
python3 loom/docs/metal_isa/inventory.py --oracle
```
