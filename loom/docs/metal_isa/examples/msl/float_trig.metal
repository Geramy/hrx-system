//@ air: sin|cos|tan
#include <metal_stdlib>
using namespace metal;

kernel void float_trig(device const float *a [[buffer(0)]],
                       device float4 *out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
  float c;
  float s = sincos(a[i], c);
  out[2 * i] = float4(s, c, tan(a[i]), sin(a[i]));
  out[2 * i + 1] = float4(sinpi(a[i]), cospi(a[i]), tanpi(a[i]), cos(a[i]));
}
