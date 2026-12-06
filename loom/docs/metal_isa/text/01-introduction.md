# Introduction

This manual describes the instructions that a compute kernel can use on the GPU
of the Apple M5 family. It is written for people who write kernels in Loom or in
the Metal Shading Language (MSL), and for people who work on the Loom compiler.

Apple documents MSL but not the machine instructions below it. The lowest level
that a compiler can target is AIR, a form of LLVM bitcode. The operating system
translates AIR to machine code when it creates a pipeline. An *instruction* in
this manual is therefore one AIR operation: either an LLVM instruction such as
`fadd`, or a call to a function whose name starts with `air.`.

!figure compile_path: From source to machine code

## Scope

The manual covers the compute side of GPU family Apple10 on macOS 26, which Loom
calls `metal:apple10`. Where an instruction needs macOS 27, its entry says so.
Textures, ray tracing and the render pipeline are not covered. Their AIR names
are listed in [Appendix B](#other-names), so that a name missing from the index
can be found there.

Apple can change AIR with any release. The names and types in this manual are
those of Metal 4.0, which produces AIR version 2.8.

## How to read an entry

Each instruction has an entry with the same layout:

- The box under the title gives the AIR form. *T* stands for any of the types
  listed under Types, and `vN` in front of a type is a vector of N elements.
- **MSL** gives the function or operator that produces the instruction.
- **Loom** gives the operation that the Loom compiler turns into it. An entry
  without this line has no direct Loom form at this revision.
- **Availability** gives the oldest GPU family and system, when they matter for
  an M5.
- **Operation** states the result in pseudocode.
- **Example** gives complete kernels. All of them compile. The AIR below them is
  what the compiler produced, reduced to the lines that matter.

Every MSL example needs these lines at the top; the examples of
[Chapter 14](#tensor-ops) and the kernels that use them also need the include of
Metal Performance Primitives:

```msl
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
```

## Conventions

!table: Type names
| Name | AIR | MSL | Meaning |
|---|---|---|---|
| `i8`, `i16`, `i32`, `i64` | `i8` to `i64` | `char`, `short`, `int`, `long` | Signed integer. AIR has no unsigned types; the instruction name carries `.s` or `.u` |
| `u8` to `u64` | `i8` to `i64` | `uchar` to `ulong` | Unsigned integer |
| `f16` | `half` | `half` | IEEE half precision |
| `bf16` | `bfloat` | `bfloat` | 16-bit brain float |
| `f32` | `float` | `float` | IEEE single precision |
| `v4f16` | `<4 x half>` | `half4` | Vector of four `f16` |
| `i1` | `i1` | `bool` | True or false |

In pseudocode, `lane` is the index of the current thread in its SIMD-group, and
`x[lane]` is the value that this thread holds in `x`. A name without an index is
the value of the current thread.

One *TFLOP/s* is 10^12 floating-point operations per second; a multiply-add
counts as two. One *GB/s* is 10^9 bytes per second. All speeds were measured on
an M5 Max with 40 GPU cores and 128 GB of memory, on macOS 26.6.

## Glossary

!table: Terms
| Term | Meaning |
|---|---|
| AIR | Apple's intermediate representation: LLVM IR with `air.` functions |
| Dispatch | One command that runs a kernel over a grid of threads |
| Divergent | Differs between the lanes of a SIMD-group |
| Encoder | Host object that records dispatches into a command buffer |
| Execution width | Number of lanes in a SIMD-group: 32 |
| GEMM | General matrix multiply |
| Lane | One thread of a SIMD-group |
| metallib | File that holds compiled AIR |
| MMA | Matrix multiply-accumulate: C = A x B + C |
| Neural accelerator | Matrix unit in each core of the M5 GPU |
| SIMD-group | 32 threads that run the same instruction together. Loom: subgroup |
| Threadgroup | SIMD-groups that run on one core and share memory. Loom: workgroup |
| Uniform | The same for all lanes of a SIMD-group |
