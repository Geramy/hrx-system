//@ air: air.fma
#include <metal_stdlib>
using namespace metal;

kernel void float_fma(device const float3 *a [[buffer(0)]],
                      device float *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
  out[i] = fma(a[i].x, a[i].y, a[i].z);
}
