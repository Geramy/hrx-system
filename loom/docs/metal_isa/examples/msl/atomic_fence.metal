//@ air: air.atomic.fence
//@ std: metal3.2
#include <metal_stdlib>
using namespace metal;

kernel void fence(device float *data [[buffer(0)]],
                  device atomic_uint *ready [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
  data[i] = 1.0f;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  atomic_store_explicit(ready, 1u, memory_order_relaxed);
}
