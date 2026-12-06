//@ air: call .*(__tensorops|air\.)
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// 3x3 convolution of an NHWC image, 16 channels in, 16 channels out.
kernel void conv3x3(tensor<device half, dextents<int, 4>> image [[buffer(0)]],
                    tensor<device half, dextents<int, 4>> weights [[buffer(1)]],
                    tensor<device half, dextents<int, 4>> out [[buffer(2)]]) {
  constexpr convolution2d_descriptor desc(int4(16, 8, 8, 1), int4(16, 10, 10, 1),
                                          int2(3, 3));
  convolution2d<desc, execution_simdgroups<4>> op;
  op.run(image, weights, out);
}
