//@ air: call .*(__tensorops|air\.(init_strided|slice|get_desc))
//@ std: metal4.0
//@ flags: -mmacosx-version-min=26.2
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// C = A * B with bfloat inputs and float sums.
kernel void matmul_bf16(device bfloat *A [[buffer(0)]],
                        device bfloat *B [[buffer(1)]],
                        device float *C [[buffer(2)]],
                        constant int3 &mnk [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]]) {
  using shape = dextents<int, 2>;
  const int M = mnk.x, N = mnk.y, K = mnk.z;
  // Dimension 0 is the innermost: extents are (columns, rows).
  tensor<device bfloat, shape, tensor_inline> a(A, shape(K, M));
  tensor<device bfloat, shape, tensor_inline> b(B, shape(N, K));
  tensor<device float, shape, tensor_inline> c(C, shape(N, M));

  // Four SIMD-groups compute one 64x64 tile of C over all of K.
  constexpr auto desc =
      matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent));
  matmul2d<desc, execution_simdgroups<4>> op;

  auto a_tile = a.slice(0, int(group.y) * 64);
  auto b_tile = b.slice(int(group.x) * 64, 0);
  auto c_tile = c.slice(int(group.x) * 64, int(group.y) * 64);
  op.run(a_tile, b_tile, c_tile);
}
