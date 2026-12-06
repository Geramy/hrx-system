//@ air: air.clz|air.ctz|air.popcount
#include <metal_stdlib>
using namespace metal;

kernel void int_bitcount(device const uint *a [[buffer(0)]],
                         device uint4 *out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
  out[i] = uint4(clz(a[i]), ctz(a[i]), popcount(a[i]), 0);
}
