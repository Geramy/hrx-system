//@ air: air.hadd|air.rhadd
#include <metal_stdlib>
using namespace metal;

kernel void int_hadd(device const uchar4 *a [[buffer(0)]],
                     device uchar4 *out [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
  out[2 * i] = hadd(a[2 * i], a[2 * i + 1]);
  out[2 * i + 1] = rhadd(a[2 * i], a[2 * i + 1]);
}
