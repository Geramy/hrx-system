//@ air: call .*air.simdgroup_matrix
#include <metal_stdlib>
using namespace metal;

// C = A * B for M, N and K that are multiples of 8, row-major storage.
// One SIMD-group per 8x8 tile of C.
kernel void matmul_8x8(device const half *a [[buffer(0)]],
                       device const half *b [[buffer(1)]],
                       device float *c [[buffer(2)]],
                       constant uint3 &mnk [[buffer(3)]],
                       uint2 tile [[threadgroup_position_in_grid]]) {
  const uint N = mnk.y, K = mnk.z;
  simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint k = 0; k < K; k += 8) {
    simdgroup_half8x8 A, B;
    simdgroup_load(A, a, K, ulong2(k, tile.y * 8));
    simdgroup_load(B, b, N, ulong2(tile.x * 8, k));
    simdgroup_multiply_accumulate(sum, A, B, sum);
  }
  simdgroup_store(sum, c, N, ulong2(tile) * 8);
}
