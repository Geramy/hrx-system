//@ air: air.unpack|air.pack
#include <metal_stdlib>
using namespace metal;

kernel void pack_unpack_norm(device const uint *q [[buffer(0)]],
                             device uint *out [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
  float4 v = unpack_snorm4x8_to_float(q[i]);
  out[i] = pack_float_to_unorm4x8(saturate(v));
}
