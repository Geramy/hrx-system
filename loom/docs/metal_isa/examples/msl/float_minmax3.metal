//@ air: fmin3|fmax3|fmedian3
#include <metal_stdlib>
using namespace metal;

kernel void float_minmax3(device const half3 *a [[buffer(0)]],
                          device half3 *out [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
  half3 v = a[i];
  out[i] = half3(fmin3(v.x, v.y, v.z), fmedian3(v.x, v.y, v.z),
                 fmax3(v.x, v.y, v.z));
}
