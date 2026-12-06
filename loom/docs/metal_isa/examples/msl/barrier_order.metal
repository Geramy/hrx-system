//@ air: air.wg.barrier
//@ std: metal4.1
#include <metal_stdlib>
using namespace metal;

kernel void publish_tile(threadgroup float *tile [[threadgroup(0)]],
                         uint tid [[thread_index_in_threadgroup]]) {
  tile[tid] = float(tid);
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel,
                      thread_scope_threadgroup);
}
