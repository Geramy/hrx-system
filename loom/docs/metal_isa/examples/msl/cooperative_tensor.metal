//@ air: call .*__tensorops
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// C = max(A * B, 0): the activation runs on the result in registers.
kernel void matmul_relu(tensor<device half, dextents<int, 2>> a [[buffer(0)]],
                        tensor<device half, dextents<int, 2>> b [[buffer(1)]],
                        tensor<device half, dextents<int, 2>> c [[buffer(2)]],
                        uint2 g [[threadgroup_position_in_grid]]) {
  constexpr auto desc =
      matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent));
  matmul2d<desc, execution_simdgroup> op;
  auto a_tile = a.slice(0, int(g.y) * 32);
  auto b_tile = b.slice(int(g.x) * 32, 0);
  auto c_tile = c.slice(int(g.x) * 32, int(g.y) * 32);
  auto r = op.get_destination_cooperative_tensor<
      decltype(a_tile), decltype(b_tile), half>();
  op.run(a_tile, b_tile, r);
#pragma unroll
  for (ushort i = 0; i < r.get_capacity(); ++i) {
    if (r.is_valid_element(i)) r[i] = max(r[i], 0.0h);
  }
  r.store(c_tile);
}
