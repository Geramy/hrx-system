//@ air: asin|acos|atan
#include <metal_stdlib>
using namespace metal;

kernel void float_atrig(device const float2 *a [[buffer(0)]],
                        device float4 *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  out[i] = float4(asin(a[i].x), acos(a[i].x), atan(a[i].x),
                  atan2(a[i].y, a[i].x));
}
