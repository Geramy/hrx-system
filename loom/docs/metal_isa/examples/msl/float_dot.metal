//@ air: air.dot
#include <metal_stdlib>
using namespace metal;

kernel void float_dot(device const float4 *a [[buffer(0)]],
                      device const half4 *b [[buffer(1)]],
                      device float2 *out [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
  out[i] = float2(dot(a[2 * i], a[2 * i + 1]), dot(b[2 * i], b[2 * i + 1]));
}
