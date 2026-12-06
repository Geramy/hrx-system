//@ air: fmod
#include <metal_stdlib>
using namespace metal;

kernel void float_fmod(device const float2 *a [[buffer(0)]],
                       device float *out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
  out[i] = fmod(a[i].x, a[i].y);
}
