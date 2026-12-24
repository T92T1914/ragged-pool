# The forward kernel written in Triton

This note describes a third forward kernel for the companion, written in Triton and registered so that `torch.compile` traces into it. The two kernels in [csrc/pool.cu](csrc/pool.cu) stay, and the adaptive one from [FORWARD_KERNEL.md](FORWARD_KERNEL.md) stays the default. Nothing here has been timed, this note makes no speed claim, and no Compute Sanitizer run covers the kernel.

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
| Without the gather | inside the step | 103 | 124 |
| With the gather | 31 and 30 for each 256 items | 32 | 14 |

The count depends on the alignment of the pointers. Triton marks a pointer that is aligned to 16 bytes, as torch's allocations are, and a thread then holds four float32 or two float64 values side by side. The table was counted with that mark on all four pointers. An earlier count on the same day left the mark out and gave 221 and 204 without the gather and 18 and 10 with it, which describes a layout an ordinary call does not get.

Without the gather every thread computed three exponentials in a float32 step and five in a float64 step, 768 and 1280 across the block for 16 items. A thread needs the weight of every row it holds values from, and with 128 columns a row is spread over 32 threads in float32 and 64 in float64. Triton can send the weights to them through shared memory or let each thread compute them again. Its pass [RemoveLayoutConversions](https://github.com/triton-lang/triton/blob/v3.5.1/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp) compares the two by the bytes of the block. It charges 32 for each byte sent through shared memory and 8 for each byte of an exponential, and it counts the 16 weights of the block and not the 256 threads that compute them. It also does not know that an RTX 4090 runs double precision at 1/64 of the single precision rate. So it chose to compute them again. With the gather a thread computes one exponential for each 256 items at each of the five widths that were compiled, 1, 8, 16, 32 and 128.

## Arithmetic

Maximum, exponentials, sums and the division are in `double`, as in the other kernels, and the sums inside a block go through Triton's own reduction. Three things differ from the adaptive kernel and can change the last bits of a `double` result.

1. The order of the additions follows Triton's reduction and the steps of the loop.
2. Triton fuses a multiplication and the addition after it into one rounding by default. The companion builds its CUDA kernels with `--fmad=false`, which keeps two.
3. Each column total is divided by the denominator once. The adaptive kernel divides every weight first.

The order in the first point also depends on the address of the values. When the pointer is aligned to 16 bytes and `D` is even, Triton gives each thread two neighbouring `double` values, which changes how the rows of a block are split among the warps. With an odd `D` or an unaligned pointer the values of a thread are not neighbours. The same `double` inputs can therefore give a result with other last bits when the values start at an unaligned address, as a view into a flat buffer can. A slice of whole rows of an aligned tensor keeps the order. The adaptive kernel adds in one order whatever the address is.

## Admission and registration

`ragged_pool_cuda::pool_triton` is registered with `torch.library.triton_op`, and it launches the kernel through `torch.library.wrap_triton`. Before the launch it calls the native operation `_admitted_output`, which runs the same metadata and content checks as `pool` and returns the zero filled output. The kernel writes into that tensor, so in a traced graph the launch depends on the admission.

A logical negative view is refused at the dispatcher's `Negative` key, as the native operations do it, so a direct call of the operation and a compiled call refuse it too.

`torch.compile` keeps compiled graphs on disk, and torch puts the source of the kernel into the key it finds them by. It looks for the kernel by the bare name `wrap_triton` in the body of the operation, so the module calls it by that name. The Python around the kernel is not in the key. After a change to `block_shape` or to the launch, the folder in `TORCHINDUCTOR_CACHE_DIR` has to be cleared, and the tests use a fresh one each time.

The gradients come from the native `_backward`, attached with `register_autograd`. A second reverse derivative is refused as it is for `pool`.

## How it is selected

Triton is not a dependency of the companion. On Windows the version used with `torch==2.9.1+cu128` is `triton-windows==3.5.1.post24`.

1. `from ragged_pool_cuda.triton_forward import ragged_pool_triton` gives the function that `torch.compile` can trace into. Its inputs must be on the current CUDA device.
2. `RAGGED_POOL_CUDA_FORWARD=triton`, set before the library loads, makes the public `pool` run this kernel. `pool` itself stays one opaque operation in a captured graph.

## What ran on the card

On December 23, 2026 the companion's test suite ran three times on one RTX 4090, from one wheel built with nvcc 12.8.93 and installed with `torch==2.9.1+cu128` and `triton-windows==3.5.1.post24`. It ran once with no `RAGGED_POOL_CUDA_` variable set and twice with `RAGGED_POOL_CUDA_FORWARD=triton`, and each run passed 1472 tests and skipped 4. The wheel was built from fc678cf, a commit of the branch that adds the study of this kernel. Its package and its tests are those of 838e2c9 on the branch that adds the kernel.

1. float32. Every output that a test compared had the same bytes as the adaptive kernel's: the fourteen shapes of the forward study, 24 generated batches and the five widths at an unaligned address.
2. float64. Every output agreed with math on the CPU within the documented tolerance.
3. `torch.library.opcheck` passed with its default tests.
4. One training step under `torch.compile(backend="inductor", fullgraph=True)` matched an eager step with the adaptive kernel within the tolerance of the test, a relative 2e-4. The code Inductor wrote for it calls `_admitted_output`, launches `ragged_pool_triton_kernel` into the tensor it returned, and calls the native `_backward` in the backward graph.

Selecting `triton` can change the last bits of a `double` result. Two tests of `test_forward_kernel.py` check that the public `pool` runs the kernel the setting names: `test_public_pool_matches_the_kernel_this_process_selected` and `test_public_pool_takes_the_path_the_width_rule_names`. With `triton` selected they compare `pool` with `ragged_pool_triton` byte for byte. Before d82b754 they asked for the adaptive kernel's bytes there, and a full run at fc3d4be failed in 25 cases, the first test and 24 of the 128 widths of the second, all widths from 1 to 16 and the even ones from 18 to 32. The even widths differ because of the pairs described under Arithmetic, and the odd ones up to 15 because the adaptive kernel gives a short group to one warp. At the other 104 widths both kernels return the same bytes, so those cases cannot tell them apart. The inputs of the second test hold 1000 and -1000 in one column so that the order of the additions shows, and there one kernel returns 0 and the other at most 1e-16.

Implementation and verification use AI coding assistance, consistent with [NOTICE](NOTICE).
