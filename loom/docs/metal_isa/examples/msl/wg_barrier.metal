//@ air: air.wg.barrier
#include <metal_stdlib>
using namespace metal;

kernel void wg_barrier(threadgroup float *tile [[threadgroup(0)]],
                       device float *out [[buffer(0)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint gid [[thread_position_in_grid]]) {
  tile[tid] = float(tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out[gid] = tile[0] + tile[tid];
}
