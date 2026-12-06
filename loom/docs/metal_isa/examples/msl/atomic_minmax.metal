//@ air: air.atomic
#include <metal_stdlib>
using namespace metal;

kernel void atomic_minmax(device atomic_int *lo [[buffer(0)]],
                          device atomic_uint *hi [[buffer(1)]],
                          device const int *x [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
  atomic_fetch_min_explicit(lo, x[i], memory_order_relaxed);
  atomic_fetch_max_explicit(hi, uint(x[i]), memory_order_relaxed);
}
