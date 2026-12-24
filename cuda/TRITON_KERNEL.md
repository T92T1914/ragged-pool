# The forward kernel written in Triton

This note describes a third forward kernel for the companion, written in Triton and registered so that `torch.compile` traces into it. The two kernels in [csrc/pool.cu](csrc/pool.cu) stay, and the adaptive one from [FORWARD_KERNEL.md](FORWARD_KERNEL.md) stays the default. The cost model and the predictions below were written before the first timing run of this kernel. The note makes no general speed claim, and no Compute Sanitizer run covers the kernel.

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

## The cost model

The model predicts the time of the Triton kernel from its compiled code and from records that existed before it. Nothing was timed for it.

```text
kernel = 4.1 + (128 * doubles + 900 * steps) / 2865 microseconds
```

`steps` counts the loop steps that the program of the longest group runs, over all three loops, and `doubles` counts the double precision instructions one thread executes in them and around them. The longest group decides because a batch has at most 128 groups and the card has 128 SMs, so every program can have an SM to itself.

1. The launch floor is 4.1 microseconds, the median both CUDA kernels took on Empty groups in [the third forward run](evidence/forward-narrow-study-windows-sm89-20261125.json), where four blocks return at once.
2. One double precision instruction costs 128 cycles. An SM of this card has 128 single precision lanes and runs double precision at 1/64 of that rate, which is two instructions per cycle, and a program has 256 threads.
3. Each step waits 900 cycles for memory and for other threads. About 530 of them come from the adaptive kernel's record. Its two shapes with one group of 4096 took 245.8 microseconds at 128 columns and 133.1 at 16. Double arithmetic in the accumulation explains 183 of the first, which leaves about 59 beyond the launch for the maximum and the weights. The same 59 leave 70 for the accumulation at 16 columns, 256 steps of about 790 cycles, and 256 of those cycles are arithmetic. The other 370 stand for the shared memory and the barriers of a Triton step. No record supports that part.
4. The clock is 2865 MHz, the reading in the records of both earlier studies.

The counts come from the PTX that Triton 3.5.1 wrote for `sm_89` at the widths of the study, with all four pointers marked as aligned to 16 bytes.

| Columns | Items in a pooling step | Maximum, 256 items | Weights, 256 items | Pooling step, float32 | Pooling step, float64 |
| --- | --- | --- | --- | --- | --- |
| 1 | 256 | 10 | with the pooling step | 42 | not in the study |
| 8 | 256 | 10 and 9 | with the pooling step | 70 | 49 |
| 16 | 128 | 10 and 9 | 31 and 30 | 35 | 17 |
| 32 | 64 | 10 | 31 | 31 | not in the study |
| 128 | 16 | 10 and 9 | 31 and 30 | 32 | 14 |

Two numbers in a cell are float32 and float64. At 1 and 8 columns a pooling step already holds 256 items, so the two inner loops are one.

Around the loops, a float32 program converts the first logit, and at the end each thread divides its columns by the denominator and converts them back. A thread holds four columns in float32, or one when `D` is 1, and two in float64, where two selections come on top at 8 and 16 columns. A double precision division takes the card several instructions. The model counts it as eight, which is assumed. This part costs 0.4 to 1.7 microseconds and decides nothing on long groups.

A term for the bytes moved over the bandwidth is left out, because the records show that it does not decide the time at these sizes. The adaptive kernel took 8.2 microseconds on Full batch float64 and 9.2 on Full batch float32, although float64 moves 4.2 MB and float32 half of that. What float32 has more of is double arithmetic, because every value is converted first. That one SM can read its group faster than its double precision units use it is an assumption.

A complete call is 42 microseconds plus the kernel, plus 31 for the Triton route. The 42 are the median, over the twelve shapes that do work, of what the new route of [the complete call study](evidence/complete-call-study-windows-sm89-20261215.json) took beyond the kernel times of the third forward run. Of the 31, about 16 are the launch from Python. [The pull request that lists Triton's launch latency work](https://github.com/triton-lang/triton/pull/7771) puts a launch at 10.5 microseconds with all five of its changes, on a server with an H100. Triton 3.5.1 holds four of them. The fifth, worth 5.5 microseconds there, came after its release branch. The other 15 are assumed, for a call that enters the dispatcher and Python twice. An empty batch launches nothing, so there the two CUDA routes take the 31 microseconds of the record, and the Triton route is given its 31 on top as everywhere else.

The eager composition keeps its medians from the complete call study. For the compiled composition, the code Inductor writes was read on seven of the fourteen shapes on December 23, 2026, without timing it. The `.item()` of the check breaks the function into two graphs. An empty batch launches one Triton kernel, Empty groups two, and the five shapes with items six to nine. The three calls of `segment_reduce` stay ordinary PyTorch operations. The model gives the route four parts:

1. 100 microseconds for entering two graphs and for the wait at `.item()`. This is assumed.
2. 16 for each launch, as above. The shapes whose code was not read are given nine launches.
3. 84 for the three segment reductions. The eager composition runs 29 operations in its check, and 6 more on a shape without items or 12 more on one with them. At the 10.6 microseconds an operation takes on the two shapes without items, the check costs 307. That leaves 28 for each of the other 12, taken from the median of 641 over the eight shapes with items and no group of 1000.
4. On the four shapes with a group of 1000 items or more, whatever their eager median has above 641, because the segment reductions that run long there stay in the compiled function.

This is the weakest part of the model. The first part has no record behind it, and the third spreads the time evenly over operations that are not alike.

## Study protocol

Everything in this section is fixed before the first full timing run, and item 6 names the one change made after a trial run. [examples/triton_study.py](examples/triton_study.py) runs it.

1. The environment, the machine, the seed, the draws, the fourteen shapes and the rule for sharing the machine are those of the study in [COMPLETE_CALL.md](COMPLETE_CALL.md#study-protocol), with Triton added. The record names the Triton version. The script checks that every shape has the data of the two earlier studies.
2. Routes. `E` is the one thread per group kernel, `A` the adaptive kernel, `T` `ragged_pool_triton`, `C` the eager composition of the forward study with its one `.item()` check, and `I` the same function under `torch.compile` with the Inductor backend. `E`, `A` and `T` use the parallel admission check, and the script stops when `RAGGED_POOL_CUDA_ADMISSION` asks for the other one. `I` is compiled again for every shape with `dynamic=False`, and it keeps the graph break its `.item()` causes.
3. Correctness comes first. Every route's output is compared with float64 math on the CPU inside the documented tolerance on all fourteen shapes before any timing, and the output of every timed block is checked again. A failed comparison stops the run.
4. Complete call, all five routes: synchronize, read `time.perf_counter_ns`, one call in inference mode, synchronize, read the clock.
5. Kernel only, `E`, `A` and `T`: a pair of CUDA events around each launch, behind work that holds the stream until the host has enqueued the whole block. `E` and `A` run inside `_forward_study`, which holds the stream with a spin kernel. `T` is launched from Python, which has no spin kernel, so float64 matrix products hold the stream there. If the hold has ended before the last launch is enqueued, the block runs again behind a longer one.
6. Repeats. 20 warmups per route and shape, then 5 rounds in a rotated order with 50 samples per route in each, reported as the median with the 5th and 95th percentiles. Every compilation ends before the first sample. The card's load and its SM clock are read right after every complete call and every block of launches. The clock was added to these readings on December 24, 2026. The model assumes 2865 MHz, which the two records it takes its kernel and call times from show before and after every shape. A trial run of the script on December 23, with ten samples per route and shape, whose times are not part of the study, read 270 to 1935 MHz before and after its shapes. Readings that far from a sample do not show the clock it ran at. The predictions did not change.
7. Output. A new JSON file under `evidence` with its own schema. No existing evidence file changes.

## Predictions

The notation and the rule are those of [FORWARD_KERNEL.md](FORWARD_KERNEL.md#predictions). `A < T` means the median of `A` is more than 10 percent below the median of `T`, and `A ≈ T` means the two are within 10 percent of the smaller one. A chain holds when every pair it implies holds. Each chain is what the model's unrounded numbers give under that rule. Two pairs fall in the narrow gap where neither relation holds, `A` and `E` in the call on Many short and `A` and `T` in the kernel on Full batch float64. There the nearer relation stands. The first name in a chain is the predicted winner.

| Case | Model, `T` | Record, `A` | Kernel only | Model of the call, `E / A / T / C / I` | Complete call |
| --- | --- | --- | --- | --- | --- |
| Empty batch |  |  | no kernel runs | 31 / 31 / 62 / 364 / 116 | `E ≈ A < T < I < C` |
| Empty groups | 4.1 | 4.1 | `E ≈ A ≈ T` | 46 / 46 / 77 / 377 / 132 | `E ≈ A < T < I < C` |
| Singletons | 10.0 | 6.1 | `E ≈ A < T` | 48 / 48 / 83 / 626 / 280 | `E ≈ A < T < I < C` |
| Many short | 10.1 | 6.1 | `A < T < E` | 53 / 48 / 83 / 681 / 328 | `A < E < T < I < C` |
| Balanced | 9.9 | 9.2 | `A ≈ T < E` | 123 / 51 / 83 / 659 / 328 | `A < T < E < I < C` |
| Skewed | 42.8 | 89.1 | `T < A < E` | 2379 / 131 / 116 / 687 / 374 | `T < A < I < C < E` |
| One long | 77.2 | 133.1 | `T < A < E` | 6028 / 175 / 150 / 813 / 468 | `T < A < I < C < E` |
| Wide | 10.9 | 10.2 | `A ≈ T < E` | 479 / 52 / 84 / 618 / 328 | `A < T < I < E < C` |
| Full batch float32 | 11.7 | 9.2 | `A < T < E` | 285 / 51 / 85 / 646 / 328 | `A < T < E < I < C` |
| Full batch float64 | 9.1 | 8.2 | `A ≈ T < E` | 263 / 50 / 82 / 635 / 328 | `A < T < E < I < C` |
| One full group | 283.3 | 245.8 | `A < T < E` | 28399 / 288 / 356 / 846 / 501 | `A < T < I < C < E` |
| Narrowest full batch | 7.5 | 6.1 | `A < T < E` | 71 / 48 / 80 / 708 / 328 | `A < E < T < I < C` |
| Skewed full batch | 479.3 | 338.9 | `A < T < E` | 28827 / 381 / 552 / 754 / 441 | `A < I < T < C < E` |
| Widest singletons | 10.0 | 5.1 | `A < T < E` | 55 / 47 / 83 / 629 / 328 | `A < E < T < I < C` |

All times are microseconds. Three patterns stand behind the chains.

1. Kernel only, long groups. The Triton kernel finishes first on Skewed and One long, with 32 and 16 columns. There a lane of the adaptive kernel adds one value per step and waits for memory after each, and a thread of the Triton kernel adds eight. The adaptive kernel finishes first on the two long groups with 128 columns, where double arithmetic sets the pace. On One full group the Triton kernel saves some of it, 3584 double instructions per thread in the pooling loop against 4096, because it fuses a product with its addition, but its 288 steps of waiting cost more than that. On Skewed full batch it executes more of it, 7968 against about 5950, because it combines the sums of a column across threads in every step and the adaptive kernel does so once at the end.
2. Kernel only, short groups. The warp path of the adaptive kernel does no work for items a group does not have. A Triton program always computes its whole block, 256 exponentials for a group of one item, so it loses 1 to 5 microseconds on Singletons, Many short, Narrowest full batch and Widest singletons.
3. Complete call. The adaptive route wins wherever its kernel is short, because the Triton route pays about 31 microseconds more on the host. Only on Skewed and One long does the kernel save more than that.

Two more predictions concern the numbers themselves.

1. On every float64 shape the largest difference between `T` and `A` is below `1e-14`.
2. On the four shapes with a group of 1000 items or more, the median kernel time of `T` is within 25 percent of the model's number.

The record also says whether repeated runs of `T` give identical bytes and whether `T` and `A` agree byte for byte on the float32 shapes. Neither is a prediction, because the test suite had already shown both on December 23, 2026, before this section was committed.

### Where a miss is likely

1. The 900 cycles of waiting. With 400 in their place the model gives 233 microseconds for One full group, and with 1500 it gives 344.
2. The compiled composition, for the reasons given above.
3. The 42 microseconds. Over the twelve shapes what they stand for runs from 38 to 84, and the 84 belong to One full group.
4. Kernels of 5 to 10 microseconds. The event timer moves in steps of about 1.02 microseconds, so two medians one step apart can miss `≈` and `<` alike, as the forward study found. That touches the predicted ties on Balanced, Wide and Full batch float64.

## Limits

The study covers one card in one machine with one driver, one toolkit, one Triton build and the bounded sizes of the companion. The backward is not timed, and neither is the first call of each kernel, which compiles it. A model that holds here says nothing about another card, and nothing in this note is a general speed claim.

Implementation and verification use AI coding assistance, consistent with [NOTICE](NOTICE).
