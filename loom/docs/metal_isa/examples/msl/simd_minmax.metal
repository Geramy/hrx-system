//@ air: air.simd_
#include <metal_stdlib>
using namespace metal;

kernel void simd_minmax(device const float *x [[buffer(0)]],
                        device const int *y [[buffer(1)]],
                        device float2 *out [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
  out[i] = float2(simd_max(x[i]), simd_min(y[i]));
}
