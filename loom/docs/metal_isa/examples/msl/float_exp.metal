//@ air: exp
#include <metal_stdlib>
using namespace metal;

kernel void float_exp(device const float *a [[buffer(0)]],
                      device float4 *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
  out[i] = float4(exp(a[i]), exp2(a[i]), exp10(a[i]), precise::exp(a[i]));
}
