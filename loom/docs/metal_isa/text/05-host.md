# The host interface {#host}

The host loads a metallib, creates a pipeline for each kernel, and records
dispatches into command buffers.

!figure host_objects: Command buffers, encoders and dispatches

## Loading code

A metallib holds AIR. The operating system translates it when the host creates a
pipeline, which takes 20 to 50 milliseconds for a typical kernel; the result is
cached on disk. Three things matter for a program that writes metallibs itself:

- The file holds a hash of the AIR. The cache trusts it: if two different modules
  carry the same hash, the second silently runs the code of the first.
- macOS 26 loads Metal 4.0 (AIR 2.8). It refuses libraries of Metal 4.1.
- The AIR must use typed pointers, and the metadata must describe every argument.
  Missing metadata crashes the compiler service.

## Dispatches and barriers

Loom's runtime uses one encoder with concurrent dispatch for a whole command
buffer. The GPU may then run dispatches at the same time and in any order. A
barrier makes the later dispatches wait for the earlier ones:

```c
id<MTLComputeCommandEncoder> encoder =
    [commandBuffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
[encoder setComputePipelineState:pipelineA];
[encoder setBuffer:x offset:0 atIndex:0];
[encoder dispatchThreadgroups:groups threadsPerThreadgroup:size];
[encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];   // B reads what A wrote
[encoder setComputePipelineState:pipelineB];
[encoder dispatchThreadgroups:groups threadsPerThreadgroup:size];
[encoder endEncoding];
```

Buffers are created with hazard tracking off, so that Metal adds no barriers of
its own. The program must then place all of them.

!table: Cost of commands
| Command | Time |
|---|---|
| Dispatch | about 2 microseconds |
| Barrier | 1.1 to 1.7 microseconds |
| Command buffer, alone | 130 to 150 microseconds |

## Between command buffers

Command buffers of one queue may overlap when hazard tracking is off. Order them
with a shared event: the first signals a value, the second waits for it. Starting
a command buffer that waited costs about 150 microseconds, so put as many
dispatches into one command buffer as possible.

!note **Never let the GPU wait for something that may not happen.** Use shared
events: the host can signal one if the command buffer that should have done so
failed. A wait that is never signaled can hang the GPU for all programs.

## Memory

All buffers are in shared memory. A *residency set* keeps buffers available to
the GPU, so that they need not be listed for each encoder.

## Metal 4

Metal 4 adds a second set of host objects, whose names start with `MTL4`. A
kernel does not depend on which set the host uses.

!table: Metal 4 objects for compute
| Object | Purpose |
|---|---|
| `MTL4CommandQueue` | Takes several command buffers in one call |
| `MTL4CommandAllocator` | Owns the memory of command buffers, so that it can be used again |
| `MTL4ArgumentTable` | Holds buffer addresses; several dispatches can share one |
| `MTL4ComputeCommandEncoder` | Records dispatches, copies and fills together |
| `MTL4CounterHeap` | Receives time stamps that the GPU writes |
| `MTL4MachineLearningCommandEncoder` | Runs a whole machine-learning model as one command |
| `MTLTensor` | A tensor that the host can bind to a kernel |

In Metal 4, hazards are never tracked. A barrier names the stages before and
after it.
