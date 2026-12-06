//@ air: air.atomic
#include <metal_stdlib>
using namespace metal;

kernel void atomic_exchange_example(device atomic_uint *a [[buffer(0)]],
                                    device uint *old [[buffer(1)]],
                                    uint i [[thread_position_in_grid]]) {
  old[i] = atomic_exchange_explicit(a, i, memory_order_relaxed);
}
