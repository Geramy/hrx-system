//@ air: air.atomic
#include <metal_stdlib>
using namespace metal;

kernel void atomic_bitwise(device atomic_uint *bits [[buffer(0)]],
                           uint i [[thread_position_in_grid]]) {
  atomic_fetch_or_explicit(bits + i / 32, 1u << (i % 32), memory_order_relaxed);
  atomic_fetch_and_explicit(bits + 8, ~i, memory_order_relaxed);
  atomic_fetch_xor_explicit(bits + 9, i, memory_order_relaxed);
}
