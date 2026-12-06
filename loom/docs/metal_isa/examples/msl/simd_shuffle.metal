//@ air: air.simd_shuffle
#include <metal_stdlib>
using namespace metal;

kernel void shuffle_reverse(device const float *x [[buffer(0)]],
                            device float *out [[buffer(1)]],
                            uint i [[thread_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  out[i] = simd_shuffle(x[i], ushort(31 - lane));
}
