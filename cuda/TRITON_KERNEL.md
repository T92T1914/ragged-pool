# The forward kernel written in Triton

This note describes a third forward kernel for the companion, written in Triton and registered so that `torch.compile` traces into it. The two kernels in [csrc/pool.cu](csrc/pool.cu) stay, and the adaptive one from [FORWARD_KERNEL.md](FORWARD_KERNEL.md) stays the default. Nothing here has been timed, and this note makes no speed claim.

## The mapping

`ragged_pool_triton_kernel` in [src/ragged_pool_cuda/triton_forward.py](src/ragged_pool_cuda/triton_forward.py) launches one program per group. A program has 8 warps, the 256 threads a block of the adaptive kernel has. It reads the two offsets of its group, and the program of an empty group returns and leaves the zeros the output was allocated with.

Triton works on blocks whose sides are powers of two, while a group has any length up to 4096 and a row any width up to 128. Two masks close that gap.

1. Columns. The block is as wide as the smallest power of two that covers `D`. Columns past `D` are neither read nor written.
2. Items. Loops walk the group in steps of a fixed number of items, and items past the end of the group get the weight 0.

The program has three loops. The first finds the maximum logit, 256 logits at a time. The second takes the group 256 items at a time, so each thread computes one weight `exp(l - m)`, and adds those weights into the denominator. Inside it, the third reads the values in steps of 16 to 256 items, chosen so that a block never holds more than 2048 entries. It picks the weights of its step with `tl.gather`, which hands them over in shared memory, and adds weight times value into one sum per column. The program then divides each column by the denominator and casts once to the input dtype. `D` is a constant of the kernel, so a new `D` or dtype compiles the kernel on its first call. Triton also compiles again when the alignment of a pointer changes, as it can for a sliced input.

Every length takes this one path. The adaptive kernel gives a short group to a single warp, and this kernel does not.

### Why the weights go through a gather

The first version of the kernel had two loops and no gather. It computed the weights of a step of 16 to 256 items and multiplied them into the values of the same step. On December 23, 2026, before either version had run on a card, Triton compiled both for `sm_89`, and the PTX was counted. With 128 columns and steps of 16 items, one thread executes this many double precision instructions:

| Version | Weights and denominator | One step of 16 items, float32 | One step of 16 items, float64 |
| --- | --- | --- | --- |
| Without the gather | inside the step | 221 | 204 |
| With the gather | 31 and 30 for each 256 items | 18 | 10 |

Without the gather every thread computed nine exponentials in a step, 2304 across the block for 16 items. A thread needs the weight of every row it holds values from, and 128 columns put the same row in 128 threads. Triton can send the weights to them through shared memory or let each thread compute them again. Its pass [RemoveLayoutConversions](https://github.com/triton-lang/triton/blob/v3.5.1/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp) compares the two by the bytes of the block. It charges 32 for each byte sent through shared memory and 8 for each byte of an exponential, and it counts the 16 weights of the block and not the 256 threads that compute them. It also does not know that this card runs double precision at 1/64 of the single precision rate. So it chose to compute them again. A gather always goes through shared memory, and with it each exponential is computed once.

## Arithmetic

Maximum, exponentials, sums and the division are in `double`, as in the other kernels, and the sums inside a block go through Triton's own reduction. Three things differ from the adaptive kernel and can change the last bits of a `double` result.

1. The order of the additions follows Triton's reduction and the steps of the loop.
2. Triton fuses a multiplication and the addition after it into one rounding by default. The companion builds its CUDA kernels with `--fmad=false`, which keeps two.
3. Each column total is divided by the denominator once. The adaptive kernel divides every weight first.

## Admission and registration

`ragged_pool_cuda::pool_triton` is registered with `torch.library.triton_op`, and it launches the kernel through `torch.library.wrap_triton`. Before the launch it calls the native operation `_admitted_output`, which runs the same metadata and content checks as `pool` and returns the zero filled output. The kernel writes into that tensor, so in a traced graph the launch depends on the admission.

The gradients come from the native `_backward`, attached with `register_autograd`. A second reverse derivative is refused as it is for `pool`.

## How it is selected

Triton is not a dependency of the companion. On Windows the version used with `torch==2.9.1+cu128` is `triton-windows==3.5.1.post24`.

1. `from ragged_pool_cuda.triton_forward import ragged_pool_triton` gives the function that `torch.compile` can trace into. Its inputs must be on the current CUDA device. An eager call refuses a logical negative view as `pool` does.
2. `RAGGED_POOL_CUDA_FORWARD=triton`, set before the library loads, makes the public `pool` run this kernel. `pool` itself stays one opaque operation in a captured graph.
