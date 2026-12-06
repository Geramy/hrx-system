//@ air: load |store
#include <metal_stdlib>
using namespace metal;

kernel void load_store(device const float4 *in [[buffer(0)]],
                       device float4 *out [[buffer(1)]],
                       constant float &scale [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
  out[i] = in[i] * scale;
}
