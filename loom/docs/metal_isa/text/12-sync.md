# Barriers and atomics {#sync-ops}

The arguments of these instructions are numbers:

!table: Barrier and atomic arguments
| Argument | Values |
|---|---|
| flags: the memory to order | 0 none, 1 device, 2 threadgroup, 3 both |
| order | 0 relaxed, 5 sequentially consistent; with MSL 4.1 also 2 acquire, 3 release, 4 both |
| scope: the threads to order | 0 one thread, 1 threadgroup, 2 device, 4 SIMD-group |

@entry wg-barrier
title: Threadgroup barrier
air: void @air.wg.barrier(i32 flags, i32 scope)
msl: `threadgroup_barrier`
loom: `kernel.barrier<workgroup>` for threadgroup memory, `kernel.barrier<global>` for device memory
covers: air.wg.barrier
examples: msl/wg_barrier.metal loom/barrier.loom msl/barrier_order.metal
---
Each thread waits until all threads of the threadgroup have arrived. Memory
named by the flags is then in order: what any of them wrote before the barrier
is visible to all of them after it.
@notes
- All threads of the threadgroup must reach the same barrier, the same number of
  times. A barrier inside a divergent branch can hang the GPU.
- The flag `mem_threadgroup` does not order device memory.
- A barrier says nothing about other threadgroups.
- MSL 4.1 adds forms that name the memory order; the AIR call then has three
  arguments.
@end

@entry simdgroup-barrier
title: SIMD-group barrier
air: void @air.simdgroup.barrier(i32 flags, i32 scope)
msl: `simdgroup_barrier`
loom: `kernel.barrier<workgroup> scope(subgroup)`
covers: air.simdgroup.barrier
examples: msl/simdgroup_barrier.metal loom/subgroup_barrier.loom
---
As the threadgroup barrier, for the 32 threads of one SIMD-group. It is enough
when the lanes of a SIMD-group exchange data through threadgroup memory.
@end

@entry atomic-fence
title: Fence
air: void @air.atomic.fence(i32 flags, i32 order, i32 scope)
msl: `atomic_thread_fence`
loom: the ordering of a `view.atomic` operation, such as `{ordering = acq_rel}`
since: MSL 3.2
covers: air.atomic.fence
examples: msl/atomic_fence.metal loom/atomic_fence.loom
---
Orders the memory accesses before it against those after it, without waiting for
other threads. Together with an atomic flag, it hands data from one thread to
another.
@op
thread 1                                thread 2
  write data                              if atomic_load(flag) == 1
  fence(device, seq_cst, device)            fence(device, seq_cst, device)
  atomic_store(flag, 1)                     read data
@notes
- Loom places a fence before and after an atomic operation that asks for an
  ordering.
- `fence(0, 0, 0)` orders nothing. Loom puts it in loops to keep the GPU compiler
  from reordering across iterations; see [program flow](#program-flow).
- Thread 2 must test the flag once, not wait for it: nothing guarantees that
  thread 1 runs at the same time.
@end

@entry atomic-load-store
title: Atomic load and store
air: i32 @air.atomic.global.load.i32(i32 addrspace(1)* p, i32 order, i32 scope, i1 volatile)
air: void @air.atomic.global.store.i32(i32 addrspace(1)* p, i32 value, i32 order, i32 scope, i1 volatile)
msl: `atomic_load_explicit`, `atomic_store_explicit`
loom: `view.atomic.load`, `view.atomic.store`
types: `i32`, `u32`, `f32`, `bool`; `global` for device memory, `local` for threadgroup memory
covers: air.atomic.load air.atomic.store
examples: msl/atomic_load_store.metal loom/atomic_load_store.loom
---
Reads or writes one value in a single step.
@notes
- With MSL 4.0, the only order is relaxed. Use [fences](#i-atomic-fence) for the
  rest.
@end

@entry atomic-exchange
title: Atomic exchange
air: i32 @air.atomic.global.xchg.i32(i32 addrspace(1)* p, i32 value, i32 order, i32 scope, i1 volatile)
msl: `atomic_exchange_explicit`
loom: `view.atomic.rmw<xchgi>`
types: `i32`, `u32`, `f32`, `bool`
covers: air.atomic.xchg
examples: msl/atomic_exchange.metal loom/atomic_exchange.loom
---
Writes a value and returns the old one.
@op
old = *p;  *p = value;  return old
@end

@entry atomic-cmpxchg
title: Atomic compare and exchange
air: i32 @air.atomic.global.cmpxchg.weak.i32(i32 addrspace(1)* p, i32* expected, i32 desired, i32 order, i32 failure_order, i32 scope, i1 volatile)
msl: `atomic_compare_exchange_weak_explicit`
loom: `view.atomic.cmpxchg`
types: `i32`, `u32`, `f32`, `bool`
covers: air.atomic.cmpxchg.weak
examples: msl/atomic_cmpxchg.metal loom/atomic_cmpxchg.loom
---
Writes a value if the memory holds the expected one.
@op
old = *p
if old == *expected
  *p = desired              // a weak exchange may skip this
else
  *expected = old
@notes
- Weak means that the write can fail even if the values match. Call it in a loop.
- 8-bit and 16-bit atomics do not exist. Loom builds them from a loop around a
  32-bit exchange.
@end

@entry atomic-add
title: Atomic add and subtract
air: i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* p, i32 value, i32 order, i32 scope, i1 volatile)
air: float @air.atomic.global.add.f32(float addrspace(1)* p, float value, i32 order, i32 scope, i1 volatile)
msl: `atomic_fetch_add_explicit`, `atomic_fetch_sub_explicit`
loom: `view.atomic.rmw<addi>`, `view.atomic.reduce<addf>`
types: `i32`, `u32`; `f32` in device memory
covers: air.atomic.add air.atomic.sub
examples: msl/atomic_add.metal loom/atomic_add.loom loom/atomic_add_f32.loom
---
Adds to memory and returns the old value.
@op
old = *p;  *p = old + value;  return old
@notes
- `f32` addition in threadgroup memory needs MSL 4.1 and macOS 27.
- The order in which threads add is not defined, so a sum of `f32` values differs
  from run to run.
@end

@entry atomic-minmax
title: Atomic minimum and maximum
air: i32 @air.atomic.global.min.s.i32(i32 addrspace(1)* p, i32 value, i32 order, i32 scope, i1 volatile)
air: i32 @air.atomic.global.max.u.i32(i32 addrspace(1)* p, i32 value, i32 order, i32 scope, i1 volatile)
msl: `atomic_fetch_min_explicit`, `atomic_fetch_max_explicit`
loom: `view.atomic.reduce<minsi>`, `view.atomic.reduce<maxui>`
types: `i32`, `u32`
covers: air.atomic.min air.atomic.max
examples: msl/atomic_minmax.metal loom/atomic_minmax.loom
---
Keeps the smaller or larger value in memory and returns the old one. There is no
floating-point form; Loom builds one from compare and exchange.
@end

@entry atomic-ulong
title: 64-bit atomic minimum and maximum
air: void @air.atomic.global.max.u.i64(i64 addrspace(1)* p, i64 value, i32 order, i32 scope, i1 volatile)
msl: `atomic_min_explicit`, `atomic_max_explicit` on `atomic_ulong`
loom: `view.atomic.reduce<maxui>` on `i64`
types: `u64` in device memory
covers: air.atomic.(min|max)
examples: msl/atomic_ulong.metal loom/atomic_max_i64.loom
---
Keeps the smaller or larger 64-bit value. The old value is not returned. These
are the only 64-bit atomics that MSL offers for buffers.
@notes
- Useful to find the best of many candidates: put the score in the upper 32 bits
  and the candidate's number in the lower 32.
@end

@entry atomic-bitwise
title: Atomic and, or, xor
air: i32 @air.atomic.global.or.u.i32(i32 addrspace(1)* p, i32 value, i32 order, i32 scope, i1 volatile)
msl: `atomic_fetch_and_explicit`, `atomic_fetch_or_explicit`, `atomic_fetch_xor_explicit`
loom: `view.atomic.reduce<andi>`, `view.atomic.reduce<ori>`, `view.atomic.reduce<xori>`
types: `i32`, `u32`
covers: air.atomic.and air.atomic.or air.atomic.xor
examples: msl/atomic_bitwise.metal loom/atomic_bitwise.loom
---
Combines a value with memory bit by bit and returns the old value.
@end

@entry atomic-wait
title: Wait for and wake a thread
air: i32 @air.atomic.local.wait.simdgroup.i32(i32 addrspace(3)* p, i32 old, i32 order, i32 scope, i32 flags, i1 volatile)
air: void @air.atomic.local.notify.all.simdgroup.i32(i32 addrspace(3)* p, i1 volatile)
msl: `atomic_wait_explicit_simdgroup`, `atomic_notify_one_simdgroup`, `atomic_notify_all_simdgroup`
since: MSL 4.1, macOS 27
covers: air.atomic.wait.* air.atomic.notify.* air.simdgroup_atomic.*
examples: msl/atomic_wait_notify.metal
---
Waits until a value in memory changes, and wakes the SIMD-groups that wait for
it.
@notes
- A thread that waits for one that never runs hangs the GPU. Wait only for
  threads of the same threadgroup.
@end

@entry yield
title: Yield
air: void @air.yield_simdgroup(i32 t)
msl: `yield_simdgroup`
since: MSL 4.1, macOS 27
covers: air.yield_simdgroup
examples: msl/yield_simdgroup.metal
---
Lets the core run another SIMD-group first. It helps a loop that waits for
another thread of the threadgroup. Apple does not document the argument.
@end
