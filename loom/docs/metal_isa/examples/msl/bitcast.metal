//@ air: bitcast
#include <metal_stdlib>
using namespace metal;

kernel void bitcast_example(device const uint *bits [[buffer(0)]],
                            device float *f [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
  half2 h = as_type<half2>(bits[i]);
  f[i] = as_type<float>(bits[i + 1]) + float(h.x) + float(h.y);
}
