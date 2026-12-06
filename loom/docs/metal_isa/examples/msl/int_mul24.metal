//@ air: air.mul24|air.mad24
#include <metal_stdlib>
using namespace metal;

kernel void int_mul24(device const uint3 *a [[buffer(0)]],
                      device uint2 *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
  uint3 x = a[i] & 0xffffff;
  out[i] = uint2(mul24(x.x, x.y), mad24(x.x, x.y, x.z));
}
