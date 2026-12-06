//@ air: fmin|fmax
#include <metal_stdlib>
using namespace metal;

kernel void float_minmax(device const float2 *a [[buffer(0)]],
                         device float2 *out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
  out[i] = float2(fmin(a[i].x, a[i].y), precise::fmax(a[i].x, a[i].y));
}
