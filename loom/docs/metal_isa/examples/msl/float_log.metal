//@ air: log
#include <metal_stdlib>
using namespace metal;

kernel void float_log(device const float *a [[buffer(0)]],
                      device float4 *out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
  out[i] = float4(log(a[i]), log2(a[i]), log10(a[i]), precise::log2(a[i]));
}
