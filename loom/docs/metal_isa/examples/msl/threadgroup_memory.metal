//@ air: addrspace\(3\)
#include <metal_stdlib>
using namespace metal;

kernel void threadgroup_memory(device const half *in [[buffer(0)]],
                               device half *out [[buffer(1)]],
                               threadgroup half *tile [[threadgroup(0)]],
                               uint gid [[thread_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  tile[tid] = in[gid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out[gid] = tile[tid ^ 1];
}
