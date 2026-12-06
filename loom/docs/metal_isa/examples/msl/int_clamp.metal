//@ air: air.clamp
#include <metal_stdlib>
using namespace metal;

kernel void quantize(device const int4 *a [[buffer(0)]],
                     device char4 *out [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
  out[i] = char4(clamp(a[i], -128, 127));
}
