//@ air: coherent
//@ std: metal3.2
#include <metal_stdlib>
using namespace metal;

kernel void publish(coherent device uint *data [[buffer(0)]],
                    device atomic_uint *flag [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
  data[i] = data[i + 1] + 1u;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  atomic_store_explicit(flag, 1u, memory_order_relaxed);
}
