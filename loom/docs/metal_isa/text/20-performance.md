# Performance {#performance}

All numbers were measured on an M5 Max with 40 GPU cores.

## Arithmetic

!figure rates_chart: Peak rates, in 10^12 operations per second

Matrix instructions are over four times as fast as ordinary `f32` arithmetic with
16-bit inputs, and nine times with 8-bit integers. `bf16` is a storage format:
convert it or feed it to a matrix instruction, but do not compute with it. The
16x16x16 instruction is as fast with `f32` inputs as with `f16`, but uses only 11
bits of them.

## Matrix multiplication

!figure tile_chart: f16 matrix multiplication with matmul2d, by tile of the result

Six rules keep the neural accelerator busy:

- **Give each SIMD-group a 32x32 tile of the result or more.** With 16x32, the
  rate falls to 31 to 39 TFLOP/s; with 16x16, to 16 to 25.
- **Step K by 32 or more.** Steps of 16 cost 5 to 25%.
- **One tile per SIMD-group.** With tiles kept in registers, one 32x32 tile
  reached 37 TFLOP/s, two tiles 29, and four tiles 12.
- **Mind the loads.** At full speed, the core can execute only about 250 other
  instructions per SIMD-group for each 32x32x32 product. Unpacking quantized
  weights can take more. If the weights are used for many rows, unpack them once
  into threadgroup memory: in one kernel this was 1.3 to 1.5 times faster.
- **Keep the loop over K rolled.** A kernel that unrolled it inside each block of
  unpacked weights ran out of registers. Rolled, it was 1.21 times as fast; with
  one tile per SIMD-group as well, 1.31 times; and 1.40 times when it also loaded
  the next block ahead. The results were the same bit for bit.
- **Watch the registers.** Values that do not fit go to slower memory. A kernel for
  mixtures of experts moved about 500 bytes per thread that way. Rewritten with a
  simpler loop and contiguous loads, it moved 48, and went from 36 to 48 TFLOP/s.

## Memory

A kernel that reads 590 GB/s uses all of the memory bandwidth. At that point no
change to its arithmetic will help. A matrix-vector product is in this regime: it
uses each weight once. So is the generation of text one token at a time.

- Read each byte once. Keep it in registers or threadgroup memory if it is needed
  again.
- Align data to 16 bytes and load 16 bytes at a time.
- Arrange data so that neighboring lanes read neighboring bytes.

## Commands

A dispatch takes 2 microseconds and a barrier 1 to 2, whatever the kernel does.
A model with 800 dispatches per token spends 2 to 3 milliseconds on them.

- Merge small kernels that run one after the other.
- Let independent dispatches share one barrier.
- Use one command buffer for everything up to the next decision of the host.

## Measuring

- Use inputs of 384 MB or more in total, cycled so that no input is in the cache.
- Compare two kernels in alternation, several times, on an idle machine. Compare
  neighboring runs only: after some two minutes of full load, speed has dropped by
  12 to 17%, probably from heat.
- Measure the kernel in the program as well. Orders of small kernels have changed
  between a benchmark and the program.
- Fewer instructions do not mean less time. Versions with 30% fewer have been
  slower.
