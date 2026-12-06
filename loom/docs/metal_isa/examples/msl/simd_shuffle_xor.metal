//@ air: air.simd_shuffle
#include <metal_stdlib>
using namespace metal;

kernel void butterfly(device const float2 *x [[buffer(0)]],
                      device float2 *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
  float2 peer = simd_shuffle_xor(x[i], ushort(16));
  out[i] = x[i] + peer;
}
