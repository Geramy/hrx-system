# Memory {#memory-chapter}

## Address spaces

!table: Address spaces
| Number | MSL | Loom | Shared by | Lifetime |
|---|---|---|---|---|
| 0 | `thread` | values, private allocations | one thread | the thread |
| 1 | `device` | `buffer` arguments | everything | until the host frees it |
| 2 | `constant` | constant arguments | everything, read only | until the host frees it |
| 3 | `threadgroup` | `buffer.alloca<workgroup>` | one threadgroup | the threadgroup |
| 8 | (generic) | none | depends on the pointer | MSL 4.1 only |

In Loom, workgroup storage beyond 32,768 bytes is placed in a pool of device
memory. This works, but it is slower to synchronize than threadgroup memory.

## Memory hierarchy

!figure memory_levels: Where data lives

Reading memory in order is fast; the limit is about 590 GB/s for all cores
together. Data that stays in the system-level cache can be read at 752 GB/s, so
a benchmark that reads the same few megabytes again and again measures the cache
and not the memory. Use inputs of at least 384 MB in total to measure memory.

## Alignment

Each load and store states an alignment, and the address must be a multiple of
it. The hardware ignores the low bits of an address that is not: the load
silently reads from the address below. For example, an `i32` load with alignment
4 at byte 2 reads bytes 0 to 3.

State the alignment that the data really has. In MSL, use `packed_` types. In
Loom, put it in the type of the view:

```loom
%view = buffer.view %data[%offset] : buffer -> view<8xi32, align(2)>
```

A stated alignment below the natural one costs speed: reading sixteen-byte
vectors with alignment 2 in place of 16 was 1.6 times slower in one kernel.

Blocks of 34 or 210 bytes, such as Q8_0 and Q6_K, start at even addresses only.

## Ordering

Threads see each other's writes only through barriers, fences and atomics.

!table: How to order memory
| Between | Use |
|---|---|
| Two accesses of one thread | nothing |
| Lanes of a SIMD-group | `simdgroup_barrier` |
| Threads of a threadgroup | `threadgroup_barrier` with the memory flag |
| Dispatches of an encoder | `memoryBarrier` on the encoder |
| Command buffers | a shared event |

A threadgroup barrier says which memory it orders. `mem_threadgroup` does not
order device memory: to hand device data to another thread of the threadgroup,
pass `mem_device` as well.

!figure ordering: Ordering of dispatches in a concurrent encoder

!note **Barriers between dispatches are not optional.** Removing them has hung
the GPU so that only a restart of the machine helped. A kernel must not wait for
another threadgroup to make progress, and the GPU must not wait for work that
the host may never finish.
