# Kernel inputs and control {#kernel-inputs}

A kernel receives buffers and *built-in inputs*, such as its position in the
grid. Built-in inputs are arguments of the AIR function; the metadata of the
function says which argument is which. Reading one costs nothing.

@entry inputs-grid
title: Grid and threadgroup position
air: !{i32 N, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", ...}
msl: `thread_position_in_grid`, `thread_position_in_threadgroup`, `threadgroup_position_in_grid`
msl: `threads_per_grid`, `threads_per_threadgroup`, `threadgroups_per_grid`, `thread_index_in_threadgroup`
loom: `kernel.workitem.dispatch.id`, `kernel.workitem.id`, `kernel.workgroup.id`, `kernel.workgroup.size`, `kernel.workgroup.count`
types: 16-bit or 32-bit unsigned integers, with one, two or three elements
covers: air.thread_position_in_grid air.thread_position_in_threadgroup air.threadgroup_position_in_grid air.threadgroups_per_grid air.threads_per_grid air.threads_per_threadgroup air.dispatch_threads_per_threadgroup air.thread_index_in_threadgroup air.get_dispatch_threads_per_threadgroup air.get_dispatch_local_size
examples: msl/inputs_grid.metal loom/kernel_inputs.loom
---
Tells a thread where it is: in the grid, in its threadgroup, and where its
threadgroup is in the grid.
@op
thread_position_in_grid =
    threadgroup_position_in_grid * threads_per_threadgroup + thread_position_in_threadgroup
@notes
- `threads_per_threadgroup` is the size of the current threadgroup, which can be
  smaller at the edge of the grid. `dispatch_threads_per_threadgroup` is the size
  that the host asked for.
@end

@entry inputs-simd
title: SIMD-group position
air: !{i32 N, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", ...}
msl: `thread_index_in_simdgroup`, `threads_per_simdgroup`, `simdgroup_index_in_threadgroup`, `simdgroups_per_threadgroup`
msl: `thread_index_in_quadgroup`, `quadgroup_index_in_threadgroup`, `thread_execution_width`
loom: `kernel.subgroup.lane.id`, `kernel.subgroup.id`, `kernel.subgroup.size`, `kernel.subgroup.count`
types: 16-bit or 32-bit unsigned integer
covers: air.thread_index_in_simdgroup air.threads_per_simdgroup air.simdgroup_index_in_threadgroup air.simdgroups_per_threadgroup air.thread_execution_width air.dispatch_simdgroups_per_threadgroup air.dispatch_quadgroups_per_threadgroup air.thread_index_in_quadgroup air.quadgroup_index_in_threadgroup air.quadgroups_per_threadgroup air.get_dispatch_quadgroups_per_threadgroup air.get_dispatch_simdgroups_per_threadgroup air.get_quadgroup_index_in_threadgroup air.get_quadgroups_per_threadgroup air.get_simdgroup_index_in_threadgroup air.get_simdgroup_size air.get_simdgroups_per_threadgroup air.get_thread_execution_width air.get_thread_index_in_quadgroup air.get_thread_index_in_simdgroup air.get_threads_per_simdgroup
examples: msl/inputs_simd.metal
---
Tells a thread its lane number and the number of its SIMD-group in the
threadgroup.
@notes
- The lane number is needed to find this lane's elements of a
  [matrix tile](#lane-layouts).
- The SIMD-group size is 32 on all Apple GPUs that Loom supports. In Loom, state
  it with `index.assume %lane [range(%lane, 0, 31)]` so that the compiler can use
  it.
- Do not compute a lane number from the position in the threadgroup. Metal does
  not promise how threads are assigned to lanes.
@end

@entry function-constant
title: Function constant
air: i1 @air.is_function_constant_defined(i8 addrspace(2)* name)
msl: `function_constant`, `is_function_constant_defined`
types: Scalars and vectors of integer, floating-point and `bool` types
covers: air.is_function_constant_defined air.function_constant
examples: msl/function_constant.metal
---
A value that the host sets when it creates the pipeline. The GPU compiler sees it
as a constant, so a branch on it disappears.
@notes
- Loom has compile-time parameters in its own language, so that a kernel is
  already specialized when it becomes AIR.
@end

@entry function-table
title: Visible function table
air: i8* @air.get_function_pointer_visible_function_table(table addrspace(1)*, i32 index)
msl: `visible_function_table`
covers: air.get_function_pointer_visible_function_table
examples: msl/function_table.metal
---
Reads a function pointer from a table that the host filled, so that a kernel can
call code chosen at run time. The call is a real call: values are saved and
restored around it.
@end

@entry indirect-dispatch
title: Encode dispatches on the GPU
air: void @air.concurrent_dispatch_threadgroups_compute_command(cb addrspace(1)*, i32 index, <3 x i32> groups, <3 x i32> size)
air: void @air.set_kernel_buffer_compute_command.p1i8(cb addrspace(1)*, i32 index, i8 addrspace(1)* buffer, i64 stride, i32 binding)
msl: `compute_command`, `set_kernel_buffer`, `concurrent_dispatch_threadgroups`, `concurrent_dispatch_threads`, `set_barrier`, `clear_barrier`, `reset`
since: MSL 2.3
covers: air.\w+_compute_command.* 
examples: msl/indirect_dispatch.metal
---
Writes commands into an indirect command buffer, which a later encoder executes.
A kernel can thus decide how much work the next kernel does, and on which
buffers.
@notes
- The host must create the indirect command buffer and allow the binding count
  and the commands used.
- For a size that is only decided at run time, an indirect dispatch argument
  buffer is simpler. Loom uses that form.
@end

@entry logging
title: Log a message
air: void @air.os_log(i8 addrspace(2)* subsystem, i8 addrspace(2)* category, i32 level, i8 addrspace(2)* format, i8* arguments, i64 size)
msl: `os_log`
since: MSL 3.2, compiler option `-fmetal-enable-logging`
covers: air.os_log
examples: msl/logging.metal
---
Sends a formatted message to the host. For debugging only: every executing
thread writes its own message.
@end
