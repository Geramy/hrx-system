//@ air: is_function_constant_defined|air.function_constant
#include <metal_stdlib>
using namespace metal;

constant uint rows [[function_constant(0)]];
constant uint rows_or_default = is_function_constant_defined(rows) ? rows : 32;

kernel void scale_rows(device float *x [[buffer(0)]],
                       uint i [[thread_position_in_grid]]) {
  x[i] *= float(rows_or_default);
}
