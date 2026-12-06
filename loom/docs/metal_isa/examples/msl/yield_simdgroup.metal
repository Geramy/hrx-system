//@ air: air.yield_simdgroup
//@ std: metal4.1
#include <metal_stdlib>
using namespace metal;

// Threads of one threadgroup take turns. The loop gives up after 64 tries.
kernel void spin_politely(threadgroup atomic_uint *lock [[threadgroup(0)]]) {
  uint tries = 0;
  while (atomic_exchange_explicit(lock, 1u, memory_order_relaxed) != 0u &&
         ++tries < 64) {
    yield_simdgroup(tries);
  }
}
