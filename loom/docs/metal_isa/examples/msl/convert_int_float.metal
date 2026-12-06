//@ air: air.convert
#include <metal_stdlib>
using namespace metal;

kernel void convert_int_float(device const char4 *q [[buffer(0)]],
                              device half4 *h [[buffer(1)]],
                              device int4 *r [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
  h[i] = half4(q[i]);
  r[i] = int4(float4(h[i]) * 2.0f);
}
