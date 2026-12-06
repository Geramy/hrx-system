//@ air: fcmp|select|air.all|air.any
#include <metal_stdlib>
using namespace metal;

kernel void float_compare(device const float4 *a [[buffer(0)]],
                          device float4 *out [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
  bool4 m = a[i] > 0.0f;
  out[i] = all(m) ? a[i] : select(float4(0), a[i], m);
}
