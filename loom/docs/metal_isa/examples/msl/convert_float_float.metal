//@ air: fpext|fptrunc|air.convert
#include <metal_stdlib>
using namespace metal;

kernel void convert_float_float(device const float *f [[buffer(0)]],
                                device half *h [[buffer(1)]],
                                device bfloat *b [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
  h[i] = half(f[i]);
  b[i] = bfloat(float(h[i]));
}
