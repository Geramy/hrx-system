//@ air: icmp|select
#include <metal_stdlib>
using namespace metal;

// Keeps the index of the larger score.
kernel void compare_select(device const int2 *score [[buffer(0)]],
                           device const uint2 *index [[buffer(1)]],
                           device uint *out [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
  bool second = score[i].y > score[i].x;
  out[i] = select(index[i].x, index[i].y, second);
}
