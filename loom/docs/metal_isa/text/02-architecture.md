# Architecture

## The GPU

The M5 Max GPU has 40 shader cores. A core runs many threads at once, and each
core has its own neural accelerator for matrix multiplication. The CPU and the
GPU share one memory, so a buffer needs no copy to move between them.

!figure gpu_overview: The GPU and one of its cores

A core has separate pipelines for half precision, single precision, and integer
and complex arithmetic. It can issue instructions of different SIMD-groups to
different pipelines at the same time. A kernel that mixes `f16` and `f32` work
can therefore run faster than one that uses a single type.

!table: Device limits
| Limit | Value |
|---|---|
| Cores | 40 |
| Lanes per SIMD-group | 32 |
| Threads per threadgroup | at most 1024 |
| Threadgroup memory per threadgroup | at most 32,768 bytes, in steps of 16 |
| Buffer arguments per kernel | at most 31 |
| Constant data passed with `setBytes` | at most 4 KB |
| Threads resident on one core | 3072, measured with 1024-thread threadgroups |
| Largest buffer | 80.6 GiB on a 128 GB machine |
| Recommended working set | 107.5 GiB on a 128 GB machine |

## Threads, SIMD-groups and threadgroups

A dispatch starts a grid of threads. The grid is cut into threadgroups, and each
threadgroup into SIMD-groups of 32 threads.

!figure thread_hierarchy: Grid, threadgroup, SIMD-group

All threads of a SIMD-group execute the same instruction. They can exchange
register values directly, with the [SIMD-group instructions](#simd-ops). All
threads of a threadgroup run on the same core, share threadgroup memory, and can
wait for each other at a [threadgroup barrier](#i-wg-barrier). Threadgroups run
in no particular order, and a thread must never wait for another threadgroup.

## Divergence

When the lanes of a SIMD-group take different sides of a branch, the hardware
runs both sides one after the other and switches lanes off as needed. Lanes that
are switched off are *inactive*. An instruction that reads other lanes sees only
the active ones.

```op
if x[lane] > 0        // lanes disagree
  A                   // runs with some lanes inactive
else
  B                   // runs with the other lanes inactive
```

Two rules follow:

- Matrix instructions and shuffles need every lane. Call them where all 32 lanes
  are active.
- A branch on a uniform condition costs little. A branch on a divergent
  condition costs the time of both sides.

## Registers

Register storage is allocated while the kernel runs, from on-chip memory that
also holds threadgroup memory, stack and cached buffer data. A kernel that keeps
many values alive at once leaves less room for other SIMD-groups and for cached
data, so fewer SIMD-groups stay resident. Metal does not report how many
registers a kernel uses.

An `f16`, `bf16` or 16-bit integer value takes half the space of a 32-bit value.

## Program flow

AIR has ordinary branches and loops. The compiler flattens short branches into
`select`. Calls are inlined unless the kernel uses a function table.

A loop needs no special instruction. Loom writes one extra call at the head of
each loop, a fence that orders no memory:

```air
call void @air.atomic.fence(i32 0, i32 0, i32 0)
```

It stops the GPU compiler from moving loads across iterations in ways that
produce wrong results. Two kinds of loops are affected: a loop that reads back
bytes which an earlier iteration wrote as part of a larger word, and a loop that
carries a 64-bit counter. Do not remove the fence from such loops.

Flags that live across iterations should be 8-bit values, not `i1`: two `i1`
values that trade places in a loop can end up equal.
