//@ air: fabs|sign
#include <metal_stdlib>
using namespace metal;

kernel void float_abs_sign(device const float *a [[buffer(0)]],
                           device float2 *out [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
  out[i] = float2(fabs(a[i]), sign(a[i]));
}
