//@ air: air.reverse_bits
#include <metal_stdlib>
using namespace metal;

kernel void int_reverse(device const uint *a [[buffer(0)]],
                        device uint *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  out[i] = reverse_bits(a[i]);
}
