//@ air: air.simdgroup_matrix
#include <metal_stdlib>
using namespace metal;

kernel void identity_scale(device half *out [[buffer(0)]],
                           constant half &s [[buffer(1)]]) {
  simdgroup_half8x8 d(s);  // s on the diagonal
  simdgroup_half8x8 f = make_filled_simdgroup_matrix<half, 8, 8>(s);
  simdgroup_store(d, out, 8);
  simdgroup_store(f, out + 64, 8);
}
