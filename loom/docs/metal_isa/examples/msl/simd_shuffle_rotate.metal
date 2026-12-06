//@ air: air.simd_shuffle
#include <metal_stdlib>
using namespace metal;

kernel void rotate_lanes(device const half4 *x [[buffer(0)]],
                         device half4 *out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
  out[i] = simd_shuffle_rotate_up(x[i], ushort(1)) +
           simd_shuffle_rotate_down(x[i], ushort(1));
}
