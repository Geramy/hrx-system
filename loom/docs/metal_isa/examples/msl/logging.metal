//@ air: air.os_log
//@ std: metal3.2
//@ flags: -fmetal-enable-logging
#include <metal_stdlib>
using namespace metal;

kernel void log_value(device const float *x [[buffer(0)]],
                      uint i [[thread_position_in_grid]]) {
  if (isnan(x[i])) {
    os_log_default.log("nan at %u", i);
  }
}
