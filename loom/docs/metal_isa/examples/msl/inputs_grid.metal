//@ air: ^!.*air\.thread
#include <metal_stdlib>
using namespace metal;

kernel void inputs_grid(device uint4 *out [[buffer(0)]],
                        uint3 gid [[thread_position_in_grid]],
                        uint3 tid [[thread_position_in_threadgroup]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint3 groups [[threadgroups_per_grid]],
                        uint3 size [[threads_per_threadgroup]],
                        uint index [[thread_index_in_threadgroup]]) {
  out[gid.x] = uint4(tid.x, group.x + groups.x, size.x, index);
}
