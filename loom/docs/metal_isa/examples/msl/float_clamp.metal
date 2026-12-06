//@ air: clamp|saturate
#include <metal_stdlib>
using namespace metal;

kernel void float_clamp(device const float2 *a [[buffer(0)]],
                        device float2 *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  out[i] = float2(clamp(a[i].x, -6.0f, 6.0f), saturate(a[i].y));
}
