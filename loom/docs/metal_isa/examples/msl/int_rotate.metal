//@ air: air.rotate
#include <metal_stdlib>
using namespace metal;

kernel void int_rotate(device const uint2 *a [[buffer(0)]],
                       device uint *out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
  out[i] = rotate(a[i].x, a[i].y);
}
