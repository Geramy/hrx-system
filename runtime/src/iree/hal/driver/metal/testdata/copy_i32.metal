// loom.metal.v1
// iree.metal.bda.v1[copy_i32].workgroup_size=4,1,1
// iree.metal.bda.v1[copy_i32].root=0,32
// iree.metal.bda.v1[copy_i32].constant_offset=32
// iree.metal.bda.v1[copy_i32].constant_length=0
// iree.metal.bda.v1[copy_i32].bindings=2
// iree.metal.bda.parameters.v1[copy_i32]=b0;b1
#include <metal_stdlib>
using namespace metal;

struct iree_hal_metal_bda_root_v1 {
  ulong binding_table_address;
  ulong constants_address;
  uint binding_base;
  uint constant_base;
  uint flags;
  uint reserved0;
};

[[max_total_threads_per_threadgroup(4)]]
kernel void copy_i32(constant uchar* iree_push [[buffer(0)]],
                     uint3 local_invocation_id [[thread_position_in_threadgroup]]) {
  constant iree_hal_metal_bda_root_v1& root =
      *reinterpret_cast<constant iree_hal_metal_bda_root_v1*>(iree_push);
  device const ulong* table =
      reinterpret_cast<device const ulong*>(root.binding_table_address);
  ulong input_aligned = table[root.binding_base + 0u];
  ulong output_aligned = table[root.binding_base + 1u];
  int lane = as_type<int>(local_invocation_id.x);
  ulong v5 = ulong(long(lane)) * 4ul;
  int value = *reinterpret_cast<device const int*>(input_aligned + v5);
  *reinterpret_cast<device int*>(output_aligned + v5) = value;
}
