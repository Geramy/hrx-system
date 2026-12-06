//@ air: air..*compute_command
#include <metal_stdlib>
using namespace metal;

struct Commands {
  command_buffer icb;
};

kernel void encode(device Commands &c [[buffer(0)]],
                   device float *data [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
  compute_command cmd(c.icb, i);
  cmd.set_kernel_buffer(data, 0);
  cmd.concurrent_dispatch_threadgroups(uint3(4, 1, 1), uint3(64, 1, 1));
}
