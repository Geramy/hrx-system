//@ air: air.atomic
#include <metal_stdlib>
using namespace metal;

kernel void claim(device atomic_uint *slot [[buffer(0)]],
                  device uint *won [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
  uint expected = 0;
  bool ok = atomic_compare_exchange_weak_explicit(
      slot, &expected, i + 1, memory_order_relaxed, memory_order_relaxed);
  won[i] = ok ? 1u : expected;
}
