//@ air: air.min3|air.max3|air.median3
#include <metal_stdlib>
using namespace metal;

kernel void int_minmax3(device const int3 *a [[buffer(0)]],
                        device int3 *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  int3 v = a[i];
  out[i] = int3(min3(v.x, v.y, v.z), median3(v.x, v.y, v.z),
                max3(v.x, v.y, v.z));
}
