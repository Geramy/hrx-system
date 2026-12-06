//@ air: air.simdgroup_matrix
#include <metal_stdlib>
using namespace metal;

kernel void transpose_tiles(device const half *in [[buffer(0)]],
                            device half *out [[buffer(1)]],
                            constant uint &stride [[buffer(2)]],
                            uint2 tile [[threadgroup_position_in_grid]]) {
  simdgroup_half8x8 m;
  simdgroup_load(m, in, stride, ulong2(tile) * 8);
  simdgroup_store(m, out, stride, ulong2(tile.yx) * 8, true);
}
