//@ air: sext|zext|trunc
#include <metal_stdlib>
using namespace metal;

kernel void convert_int_int(device const char *a [[buffer(0)]],
                            device int *w [[buffer(1)]],
                            device ushort *n [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
  w[i] = int(a[i]);
  n[i] = ushort(uint(w[i] + w[i + 1]));
}
