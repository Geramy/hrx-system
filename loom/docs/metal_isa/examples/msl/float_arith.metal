//@ air: = f(add|sub|mul|div|neg)
#include <metal_stdlib>
using namespace metal;

kernel void float_arith(device const float2 *a [[buffer(0)]],
                        device float *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  float x = a[i].x, y = a[i].y;
  out[i] = (x + y) * (x - y) / y;
}
