//@ air: air.simdgroup_matrix
#include <metal_stdlib>
using namespace metal;

kernel void mma8(device const half *a [[buffer(0)]],
                 device const half *b [[buffer(1)]],
                 device half *c [[buffer(2)]]) {
  simdgroup_half8x8 A, B, C;
  simdgroup_load(A, a, 8);
  simdgroup_load(B, b, 8);
  simdgroup_load(C, c, 8);
  simdgroup_multiply_accumulate(C, A, B, C);
  simdgroup_store(C, c, 8);
}
