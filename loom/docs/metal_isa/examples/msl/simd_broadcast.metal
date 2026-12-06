//@ air: air.simd_broadcast
#include <metal_stdlib>
using namespace metal;

kernel void broadcast(device const float *x [[buffer(0)]],
                      device float2 *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
  out[i] = float2(simd_broadcast(x[i], ushort(3)), simd_broadcast_first(x[i]));
}
