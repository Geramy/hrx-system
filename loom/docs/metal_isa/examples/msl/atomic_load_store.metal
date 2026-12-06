//@ air: air.atomic
#include <metal_stdlib>
using namespace metal;

kernel void atomic_load_store(device atomic_uint *a [[buffer(0)]],
                              threadgroup atomic_uint *t [[threadgroup(0)]],
                              uint i [[thread_position_in_grid]]) {
  uint x = atomic_load_explicit(a + i, memory_order_relaxed);
  atomic_store_explicit(t, x, memory_order_relaxed);
}
