# Memory instructions {#memory-ops}

@entry load-store
title: Load and store
air: T load T, T addrspace(A)* address, align N
air: void store T value, T addrspace(A)* address, align N
msl: pointer and array access
loom: `vector.load`, `vector.store`, `view.load`, `view.store`
types: All register types; vectors of 1, 2, 3, 4, 8 or 16 elements
examples: msl/load_store.metal loom/load_store.loom
---
Moves one value between memory and registers. The address space *A* is 1 for
device, 2 for constant and 3 for threadgroup memory.
@op
result = memory[address : address + size(T)]
@notes
- The address must be a multiple of the stated alignment; see
  [load with low alignment](#i-load-unaligned).
- Prefer one wide load to several narrow ones.
- Nothing checks the bounds of a buffer.
@end

@entry load-unaligned
title: Load with low alignment
air: <4 x half> load <4 x half>, <4 x half> addrspace(1)* address, align 2
msl: `packed_half4`, `packed_float3`, `packed_uchar4` and the other `packed_` types
loom: `vector.load` from a view with `align(N)`
types: As [load and store](#i-load-store)
examples: msl/load_packed.metal loom/load_unaligned.loom
---
Reads a vector whose address is only a multiple of the element size. The MSL
compiler splits it into element loads; Loom keeps one load with a small
alignment and leaves the choice to the GPU compiler.
@notes
- If the stated alignment is larger than the real one, the hardware rounds the
  address down and returns the wrong bytes without an error.
- Lowering the alignment of 32-bit loads from 4 to 2 made one kernel 66% slower
  and another 2% slower. Raise it wherever the data allows.
@end

@entry threadgroup-memory
title: Threadgroup memory
air: T load T, T addrspace(3)* address, align N
msl: `threadgroup` variables and arguments
loom: `buffer.alloca<workgroup>` and the usual loads and stores
types: As [load and store](#i-load-store)
examples: msl/threadgroup_memory.metal loom/workgroup_memory.loom
---
On-chip memory that the threads of one threadgroup share. It has no defined
contents when the threadgroup starts.
@notes
- At most 32,768 bytes per threadgroup. It comes out of the same on-chip memory
  as registers and cached data.
- Put a [threadgroup barrier](#i-wg-barrier) between the writes of one thread and
  the reads of another.
@end

@entry coherent
title: Coherent load and store
air: T @air.load.device_coherent.T.p1T(T addrspace(1)* address)
air: void @air.store.device_coherent.T.p1T(T value, T addrspace(1)* address)
msl: `coherent(device)`, `coherent(system)`, `coherent(threadgroup)`
types: Integers and floating point
since: MSL 3.2
covers: air.load.\w+_coherent air.store.\w+_coherent air.memcpy.coherent
examples: msl/coherent.metal
---
A load or store whose effect other threads can see, when fences order it. Use it
for device data that several threadgroups of one dispatch share.
@notes
- Without `coherent`, other threadgroups need not see a device store before the
  dispatch ends.
- Coherence orders nothing by itself. Combine it with
  [atomic operations and fences](#i-atomic-fence).
@end

@entry generic-pointer
title: Test a generic pointer
air: i1 @air.is_device_pointer(i8 addrspace(8)* p)
msl: `is_device_addrspace`, `is_threadgroup_addrspace`, `is_thread_addrspace`
since: MSL 4.1, macOS 27
covers: air.is_(device|thread|threadgroup)_pointer air.get_thread_pointer
examples: msl/generic_pointer.metal
---
Tells which address space a generic pointer points into.
@end
