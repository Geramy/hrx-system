//@ air: air.unpack|air.pack
//@ std: metal4.1
#include <metal_stdlib>
using namespace metal;

// Rounds four halves to FP8 E4M3 and saturates out-of-range values.
kernel void to_fp8(device const half4 *x [[buffer(0)]],
                   device packed_uchar4 *out [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
  auto q = pack<metal_fp8_e4m3_format>(x[i]);
  out[i] = q.as_storage_type();
}
