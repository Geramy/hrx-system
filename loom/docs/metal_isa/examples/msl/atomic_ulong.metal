//@ air: air.atomic
#include <metal_stdlib>
using namespace metal;

kernel void argmax64(device atomic_ulong *best [[buffer(0)]],
                     device const uint *score [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
  ulong key = (ulong(score[i]) << 32) | i;
  atomic_max_explicit(best, key, memory_order_relaxed);
}
