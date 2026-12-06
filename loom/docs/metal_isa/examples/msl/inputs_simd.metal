//@ air: ^!.*air\.(simdgroup|thread)
#include <metal_stdlib>
using namespace metal;

kernel void inputs_simd(device uint4 *out [[buffer(0)]],
                        uint gid [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint width [[threads_per_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint sgs [[simdgroups_per_threadgroup]]) {
  out[gid] = uint4(lane, width, sg, sgs);
}
