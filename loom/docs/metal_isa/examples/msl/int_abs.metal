//@ air: air.abs
#include <metal_stdlib>
using namespace metal;

kernel void int_abs(device const int2 *a [[buffer(0)]],
                    device uint2 *out [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
  out[i] = uint2(uint(abs(a[i].x)), absdiff(a[i].x, a[i].y));
}
