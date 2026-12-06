//@ air: = (add|sub|mul)
#include <metal_stdlib>
using namespace metal;

kernel void int_arith(device const int2 *a [[buffer(0)]],
                      device int *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
  int x = a[i].x, y = a[i].y;
  out[i] = (x + y) * (x - y);
}
