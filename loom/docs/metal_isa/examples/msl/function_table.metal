//@ air: air.get_function_pointer|air.*visible_function_table
#include <metal_stdlib>
using namespace metal;

[[visible]] float twice(float x) { return 2.0f * x; }

using fn = float(float);

kernel void call_table(visible_function_table<fn> table [[buffer(0)]],
                       device float *x [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
  x[i] = table[i & 1](x[i]);
}
