//@ air: air.simd_
#include <metal_stdlib>
using namespace metal;

kernel void simd_sum_example(device const float *x [[buffer(0)]],
                             device const half *y [[buffer(1)]],
                             device float2 *out [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
  out[i] = float2(simd_sum(x[i]), simd_product(y[i]));
}
