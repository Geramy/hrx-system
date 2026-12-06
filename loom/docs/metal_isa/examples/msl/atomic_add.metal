//@ air: air.atomic
#include <metal_stdlib>
using namespace metal;

kernel void atomic_add(device atomic_uint *count [[buffer(0)]],
                       device atomic_float *sum [[buffer(1)]],
                       device const float *x [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
  atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
  atomic_fetch_add_explicit(sum, x[i], memory_order_relaxed);
}
