//@ air: air.mad_hi|air.mad_sat
#include <metal_stdlib>
using namespace metal;

kernel void int_mad(device const int3 *a [[buffer(0)]],
                    device int2 *out [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
  out[i] = int2(madhi(a[i].x, a[i].y, a[i].z), madsat(a[i].x, a[i].y, a[i].z));
}
