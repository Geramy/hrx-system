//@ air: ldexp|frexp|ilogb|nextafter
#include <metal_stdlib>
using namespace metal;

kernel void float_exponent(device const float *a [[buffer(0)]],
                           device float4 *out [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
  int e;
  float m = frexp(a[i], e);
  out[i] = float4(m, ldexp(m, e), float(ilogb(a[i])), nextafter(a[i], 0.0f));
}
