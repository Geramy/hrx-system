//@ air: air.min|air.max
#include <metal_stdlib>
using namespace metal;

kernel void int_minmax(device const int2 *a [[buffer(0)]],
                       device const uint2 *b [[buffer(1)]],
                       device int2 *out [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
  out[i] = int2(min(a[i].x, a[i].y), int(max(b[i].x, b[i].y)));
}
