//@ air: call .*air\..*tensor
#include <metal_stdlib>
using namespace metal;

kernel void tensor_inline_example(device half *data [[buffer(0)]],
                                  constant int2 &size [[buffer(1)]],
                                  device int *out [[buffer(2)]]) {
  using shape = dextents<int, 2>;
  tensor<device half, shape, tensor_inline> t(data, shape(size.x, size.y));
  auto row = t.slice(0, 4);  // the same storage, starting at row 4
  out[0] = row.get_extent(0) + t.get_stride(1);
}
