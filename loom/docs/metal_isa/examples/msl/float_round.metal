//@ air: floor|ceil|trunc|rint|round|fract
#include <metal_stdlib>
using namespace metal;

kernel void float_round(device const float *a [[buffer(0)]],
                        device float3 *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  out[2 * i] = float3(floor(a[i]), ceil(a[i]), trunc(a[i]));
  out[2 * i + 1] = float3(rint(a[i]), round(a[i]), fract(a[i]));
}
