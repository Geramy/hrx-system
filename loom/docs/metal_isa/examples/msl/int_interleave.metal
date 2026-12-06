//@ air: air.interleave|air.deinterleave
//@ std: metal4.1
#include <metal_stdlib>
using namespace metal;

kernel void morton(device uint2 *out [[buffer(0)]],
                   uint i [[thread_position_in_grid]]) {
  ushort2 xy = deinterleave(i);
  out[i] = uint2(xy.x, interleave(xy));
}
