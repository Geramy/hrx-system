//@ air: air.unpack|air.pack
//@ std: metal4.1
#include <metal_stdlib>
using namespace metal;

// Eight bytes hold 16 signed 4-bit integers.
kernel void unpack_int4(device const packed_vec<uchar, 8> *q [[buffer(0)]],
                        device vec<half, 16> *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  packed_int4b<16> block{packed_vec<uchar, 8>(q[i])};
  out[i] = unpack<half>(block);
}
