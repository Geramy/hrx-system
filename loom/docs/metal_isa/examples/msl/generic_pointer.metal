//@ air: air.is_|air.get_
//@ std: metal4.1
#include <metal_stdlib>
using namespace metal;

half first(half *p) {
  // A generic pointer reaches any address space.
  return is_device_addrspace(p) ? p[0] : half(0);
}

kernel void generic_pointer(device half *in [[buffer(0)]],
                            device half *out [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
  out[i] = first(in + i);
}
