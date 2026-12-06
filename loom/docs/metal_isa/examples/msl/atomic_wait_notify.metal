//@ air: air.atomic
//@ std: metal4.1
#include <metal_stdlib>
using namespace metal;

kernel void wait_for_leader(threadgroup atomic_uint *ready [[threadgroup(0)]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  if (sg == 0) {
    atomic_store_explicit(ready, 1u, memory_order_relaxed);
    atomic_notify_all_simdgroup(ready);
  } else {
    atomic_wait_explicit_simdgroup(ready, 0u, memory_order_relaxed);
  }
}
