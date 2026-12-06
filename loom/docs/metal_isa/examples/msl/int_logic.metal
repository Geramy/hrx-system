//@ air: = (and|or|xor|shl|lshr|ashr)
#include <metal_stdlib>
using namespace metal;

kernel void int_logic(device const uint2 *a [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
  uint x = a[i].x, n = a[i].y & 31;
  out[i] = ((x << n) | (x >> 3)) ^ uint(int(x) >> n);
}
