//@ air: air.quad_
#include <metal_stdlib>
using namespace metal;

kernel void quad_shuffle_example(device const float *x [[buffer(0)]],
                                 device float4 *out [[buffer(1)]],
                                 uint i [[thread_position_in_grid]]) {
  out[i] = float4(quad_broadcast(x[i], ushort(0)),
                  quad_shuffle_xor(x[i], ushort(1)),
                  quad_shuffle_up(x[i], ushort(1)),
                  quad_shuffle_rotate_down(x[i], ushort(1)));
}
