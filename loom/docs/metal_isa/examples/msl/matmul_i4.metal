//@ air: call .*(__tensorops|air\.(init_strided|slice|get_desc))
//@ std: metal4.0
//@ flags: -mmacosx-version-min=26.4
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Half activations times 4-bit integer weights.
kernel void matmul_i4(tensor<device half, dextents<int, 2>> a [[buffer(0)]],
                      tensor<device int4b_format, dextents<int, 2>> b [[buffer(1)]],
                      tensor<device half, dextents<int, 2>> c [[buffer(2)]],
                      uint2 group [[threadgroup_position_in_grid]]) {
  // Four SIMD-groups compute one 64x64 tile of C over all of K.
  constexpr auto desc =
      matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent));
  matmul2d<desc, execution_simdgroups<4>> op;

  auto a_tile = a.slice(0, int(group.y) * 64);
  auto b_tile = b.slice(int(group.x) * 64, 0);
  auto c_tile = c.slice(int(group.x) * 64, int(group.y) * 64);
  op.run(a_tile, b_tile, c_tile);
}
