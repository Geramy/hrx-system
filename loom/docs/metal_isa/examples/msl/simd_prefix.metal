//@ air: air.simd_
#include <metal_stdlib>
using namespace metal;

kernel void compact_offsets(device const uint *keep [[buffer(0)]],
                            device uint2 *out [[buffer(1)]],
                            device float *p [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
  out[i] = uint2(simd_prefix_exclusive_sum(keep[i]),
                 simd_prefix_inclusive_sum(keep[i]));
  p[i] = simd_prefix_inclusive_product(p[i]) +
         simd_prefix_exclusive_product(p[i]);
}
