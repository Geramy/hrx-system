//@ air: air.extract_bits|air.insert_bits
#include <metal_stdlib>
using namespace metal;

kernel void nibble(device const uint *a [[buffer(0)]],
                   device uint2 *out [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
  uint n = extract_bits(a[i], 4u, 4u);
  out[i] = uint2(n, insert_bits(a[i], n, 28u, 4u));
}
