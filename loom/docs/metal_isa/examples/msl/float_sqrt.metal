//@ air: sqrt
#include <metal_stdlib>
using namespace metal;

kernel void float_sqrt(device const float *a [[buffer(0)]],
                       device float3 *out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
  out[i] = float3(sqrt(a[i]), rsqrt(a[i]), precise::sqrt(a[i]));
}
