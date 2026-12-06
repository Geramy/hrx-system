//@ air: air.quad_
#include <metal_stdlib>
using namespace metal;

kernel void quad_reduce(device const float *x [[buffer(0)]],
                        device float4 *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  out[i] = float4(quad_sum(x[i]), quad_max(x[i]),
                  quad_prefix_inclusive_sum(x[i]), quad_any(x[i] > 0.0f));
}
