# The forward kernel written in Triton

This note describes a third forward kernel for the companion, written in Triton and registered so that `torch.compile` traces into it. The two kernels in [csrc/pool.cu](csrc/pool.cu) stay, and the adaptive one from [FORWARD_KERNEL.md](FORWARD_KERNEL.md) stays the default. Nothing here has been timed, and this note makes no speed claim.

## The mapping

`ragged_pool_triton_kernel` in [src/ragged_pool_cuda/triton_forward.py](src/ragged_pool_cuda/triton_forward.py) launches one program per group. A program has 8 warps, the 256 threads a block of the adaptive kernel has. It reads the two offsets of its group, and the program of an empty group returns and leaves the zeros the output was allocated with.

Triton works on blocks whose sides are powers of two, while a group has any length up to 4096 and a row any width up to 128. Two masks close that gap.

1. Columns. The block is as wide as the smallest power of two that covers `D`. Columns past `D` are neither read nor written.
2. Items. A loop walks the group in steps of a fixed number of items, and items past the end of the group get the weight 0. A step holds 16 to 256 items, chosen so that a block never holds more than 2048 entries.

A first loop finds the maximum logit, 256 logits at a time. The second loop computes `exp(l - m)`, adds the weights into the denominator and adds weight times value into one sum per column. The program then divides each column by the denominator and casts once to the input dtype. `D` is a constant of the kernel, so a new `D` or dtype compiles the kernel on its first call. Triton also compiles again when the alignment of a pointer changes, as it can for a sliced input.

Every length takes this one path. The adaptive kernel gives a short group to a single warp, and this kernel does not.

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
