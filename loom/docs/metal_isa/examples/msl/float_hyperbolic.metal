//@ air: sinh|cosh|tanh
#include <metal_stdlib>
using namespace metal;

kernel void float_hyperbolic(device const float *a [[buffer(0)]],
                             device float3 *out [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
  out[2 * i] = float3(sinh(a[i]), cosh(a[i]), tanh(a[i]));
  out[2 * i + 1] = float3(asinh(a[i]), acosh(a[i]), atanh(a[i]));
}
