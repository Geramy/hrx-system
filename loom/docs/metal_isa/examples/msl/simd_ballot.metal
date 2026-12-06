//@ air: air.simd_
#include <metal_stdlib>
using namespace metal;

kernel void ballot(device const float *x [[buffer(0)]],
                   device uint4 *out [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
  simd_vote vote = simd_ballot(x[i] > 0.0f);
  simd_vote active = simd_active_threads_mask();
  out[i] = uint4(uint(simd_vote::vote_t(vote)), simd_any(x[i] > 0.0f),
                 simd_all(x[i] > 0.0f),
                 simd_is_first() ? uint(simd_vote::vote_t(active)) : 0);
}
