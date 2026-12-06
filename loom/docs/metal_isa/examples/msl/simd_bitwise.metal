//@ air: air.simd_
#include <metal_stdlib>
using namespace metal;

kernel void simd_bitwise(device const uint *x [[buffer(0)]],
                         device uint3 *out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
  out[i] = uint3(simd_and(x[i]), simd_or(x[i]), simd_xor(x[i]));
}
