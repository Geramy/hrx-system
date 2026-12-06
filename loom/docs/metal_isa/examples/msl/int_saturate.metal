//@ air: air.add_sat|air.sub_sat
#include <metal_stdlib>
using namespace metal;

kernel void int_saturate(device const char4 *a [[buffer(0)]],
                         device char4 *out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
  out[2 * i] = addsat(a[2 * i], a[2 * i + 1]);
  out[2 * i + 1] = subsat(a[2 * i], a[2 * i + 1]);
}
