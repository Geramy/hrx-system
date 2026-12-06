//@ air: air.simd_shuffle
#include <metal_stdlib>
using namespace metal;

kernel void window(device const float *x [[buffer(0)]],
                   device const float *next [[buffer(1)]],
                   device float *out [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
  out[i] = simd_shuffle_and_fill_down(x[i], next[i], ushort(2));
}
