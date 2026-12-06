//@ air: load |store
#include <metal_stdlib>
using namespace metal;

// packed_half4 needs only 2-byte alignment; half4 needs 8.
kernel void load_packed(device const packed_half4 *in [[buffer(0)]],
                        device half4 *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  out[i] = half4(in[i]);
}
