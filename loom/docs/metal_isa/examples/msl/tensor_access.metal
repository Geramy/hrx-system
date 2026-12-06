//@ air: call .*air\..*tensor
#include <metal_stdlib>
using namespace metal;

kernel void tensor_access(
    tensor<device half, dextents<int, 2>> t [[buffer(0)]],
    device half *out [[buffer(1)]],
    uint2 p [[thread_position_in_grid]]) {
  const int columns = t.get_extent(0);
  array<int, 2> at = {int(p.x), int(p.y)};
  half v = t[at];
  out[p.y * columns + p.x] = v * 2.0h;
}
