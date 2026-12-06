//@ air: air.simd_shuffle
#include <metal_stdlib>
using namespace metal;

kernel void difference(device const float *x [[buffer(0)]],
                       device float2 *out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
  out[i] = float2(x[i] - simd_shuffle_up(x[i], ushort(1)),
                  simd_shuffle_down(x[i], ushort(1)));
}
