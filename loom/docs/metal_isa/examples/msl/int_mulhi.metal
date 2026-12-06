//@ air: air.mul_hi
#include <metal_stdlib>
using namespace metal;

kernel void divide_by_7(device const uint *a [[buffer(0)]],
                        device uint *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  out[i] = mulhi(a[i], 0x24924925u);
}
