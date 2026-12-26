# A parallel admission check and backward kernel, designed before they are measured

This note fixes the design of two more pieces of the CUDA companion and writes down what a complete call is expected to do once they exist. The first is an admission check that runs on many threads. The second is a backward kernel that uses the mapping of the adaptive forward kernel in [FORWARD_KERNEL.md](FORWARD_KERNEL.md). Everything before the Results was written and committed before any timing run of this work, apart from the list of switches under How each path is selected, which now gives the defaults the study decided, and from later changes of wording, which left every prediction and limit as it was. The Results at the end came after the run. The loop with which both adaptive kernels add the weighted rows was rewritten on December 26, 2026, and no record in this repository times a complete call or the backward kernel with the new loop. The single thread check and the one thread per group backward stay in the code and can still be selected, so every comparison can be run again.

## Where a complete call spends its time today

Three runs of the forward study timed a complete call of `pool`. In each of them the time outside the kernel grows with the number of items admission reads. Take the complete call of `N` from the third run, [evidence/forward-narrow-study-windows-sm89-20261125.json](evidence/forward-narrow-study-windows-sm89-20261125.json), subtract its kernel time, subtract about 30 microseconds that even the empty batch pays, and divide by the items the admission kernel reads, `(B + 1) + N*D + N`:

| Case | Items read | Complete call | Kernel | Outside the kernel, per item |
| --- | --- | --- | --- | --- |
| Singletons | 1281 | 85.8 | 6.1 | 39 ns |
| Many short | 8833 | 366.9 | 6.1 | 37 ns |
| Narrowest full batch | 8321 | 341.9 | 6.1 | 37 ns |
| Widest singletons | 16641 | 657.0 | 5.2 | 37 ns |
| Balanced | 33825 | 1283.2 | 11.3 | 37 ns |
| Full batch float32 | 528513 | 19724.0 | 12.3 | 37 ns |
| Wide, float64 | 66057 | 2890.2 | 10.2 | 43 ns |
| Full batch float64 | 528513 | 21815.4 | 11.3 | 41 ns |

Complete calls and kernels are medians in microseconds. The first two runs show the same growth at a higher rate on some shapes, 45 to 50 nanoseconds per item on Balanced, Wide and Widest singletons against 37 to 43 in the third run, and the same 37 or 38 on Full batch float32. A call that launches a kernel pays nearer 38 microseconds than 30, as Empty groups shows, and with that floor Singletons comes to 33 nanoseconds per item while the larger shapes barely move. About 37 nanoseconds per item in float32 and 41 to 43 in float64 is what one thread spends reading an item and comparing it in `double`, about 110 clock cycles at the recorded 2865 MHz. On Full batch float32 that is 19.6 of the call's 19.7 milliseconds, against a kernel of 12.3 microseconds. None of these records timed admission on its own and no profile ran, so this split is a fit and not a measurement. Measuring it is part of what this note sets up.

The same records show the second problem. Backward, JVP and double backward still run one thread per group, and a backward call pays the same serial scan again for its inputs and its upstream gradient.

## What the contract asks of admission

The section Admission and streams of the [README](README.md) says that invalid content is refused before offset indexed numerical work and that no unvalidated offset is ever used as an address. That stays, and so does every error message. In detail:

1. On the host, `check_metadata` checks the device, layout, contiguity, rank and dtype of the inputs and the bounds `N<=4096`, `1<=D<=128` and `0<=B<=128`. `check_grad_metadata` checks the device, layout, dtype and shape of the upstream gradient, and `check_tangent_metadata` the same for a tangent against its primal. None of them reads tensor contents and nothing here changes them.
2. On the device, `validate_contents` reads the contents and sets one bit of an `int` for each kind of fault. Bit 1: an offset is outside `[0,N]`, the first is not 0, the last is not `N`, or one is smaller than the one before it. Bit 2: a value is not finite or has magnitude above 1000. Bit 4: the same for a logit. Bit 8: the same for an entry of the upstream gradient, in backward and double backward only.
3. `c10::cuda::memcpy_and_sync` copies those four bytes to the host and synchronizes the stream. Then three `TORCH_CHECK` calls test bit 1, then bits 2 and 4, then bit 8, and raise the first one that fails as a `RuntimeError` with its message.
4. `validate_tangents` does the same for JVP tangents and second upstream gradients, with one bit.

Peer libraries mostly do not pay this cost. PyTorch's [`SegmentReduce.cu`](https://raw.githubusercontent.com/pytorch/pytorch/main/aten/src/ATen/native/cuda/SegmentReduce.cu) checks lengths with `CUDA_KERNEL_ASSERT` inside its kernels. Its device generic entry in [`SegmentReduce.cpp`](https://raw.githubusercontent.com/pytorch/pytorch/v2.9.1/aten/src/ATen/native/SegmentReduce.cpp) does wait on the host when it is given lengths and `unsafe` is false, with two `.item()` reads of a minimum and a sum check, and its offsets path carries a TODO to add checks. FBGEMM's [jagged softmax backward](https://github.com/pytorch/FBGEMM/blob/main/fbgemm_gpu/src/jagged_tensor_ops/jagged_softmax_backward.cu) and `torch_scatter`'s [`segment_csr`](https://raw.githubusercontent.com/rusty1s/pytorch_scatter/master/csrc/cuda/segment_csr_cuda.cu) do not check their offsets at all. A device assert kills the CUDA context, so a caller cannot catch it and go on, and the existing tests check that a valid call works right after a refused one. So the companion keeps the check, keeps the one small copy that carries its answer to Python, and makes the part on the device fast. What the copy and its wait cost is measured, not hidden.

## The parallel admission check

`validate_contents_parallel` keeps the meaning of `validate_contents` and spreads the reading over the card.

1. Grid. Blocks of 256 threads, and `min(512, ceil(items / 2048))` blocks, at least one, where `items` is the count the serial kernel reads. That is about 8 items per thread, and a few more where one of the four loops below rounds up on its own. At the bounds the grid has 259 blocks in forward and 267 in backward, where the upstream gradient adds 16384 items, so two or three on each of the 128 SMs. The cap of 512 is never reached inside the bounds. It only limits the grid if the bounds ever grow.
2. Reading. Four loops with a grid stride: thread `t` of the grid takes offset entries `t`, `t + stride` and so on, then values, then logits, then the upstream gradient when there is one. Every loop bound comes from admitted metadata, never from an offset, so no tensor content becomes an address here either.
3. The test for each item. The serial kernel's tests move into two `__device__` functions, one for an offset entry and one for a floating point entry, and both kernels call the same functions. An offset entry `b` is tested against `offsets[b - 1]` exactly as the serial loop tests it. A floating point entry is converted to `double` and tested with `isfinite` and `fabs(x) > 1000.0`, as it is now.
4. Reduction. Each thread ORs the bits of its own items. `__reduce_or_sync` combines the 32 lanes of a warp, which compute capability 8.0 and later provide and this `sm_89` build has. In a grid of one block, the 8 warp codes go through shared memory and thread 0 stores the block's code, so that grid needs no zeroed status. In a larger grid, lane 0 of each warp whose code is not zero does one `atomicOr` into a status the host zeroed with `cudaMemsetAsync` on the same stream before the launch. A valid input therefore does no atomic at all.
5. The host side does not change. The same four byte copy, the same stream synchronization and the same three checks in the same order.

The code the host reads is the same integer as the serial kernel's for every input. Both kernels apply the same tests to the same items, and OR is associative and commutative, so neither the grid nor the order in which blocks finish can change the result. Since the host side is shared, every input the contract refuses raises the same `RuntimeError` with the same message on both paths, including an input with several kinds of fault, where the offset message still comes first.

A one block grid covers up to 2048 items, which includes the empty batch, empty groups and Singletons. Those calls enqueue exactly what the serial path enqueues, with no memset. Larger calls add one memset. That keeps the smallest calls, where a single extra enqueue is a visible share of about 30 microseconds, from paying for a speedup they cannot use.

A test on the raw bits could take the place of the `double` comparison. For float32 and float64 alike, a value fails exactly when its magnitude bits exceed those of 1000.0, so a single integer comparison would give the same answer without any double arithmetic. The shared `double` test stays because sharing the function makes the two kernels agree by construction. At the bounds it costs about three double operations for each of 528513 items, spread over 128 SMs at 2 per clock each, roughly 2 microseconds.

`validate_tangents_parallel` follows the same pattern with one bit, for JVP and double backward.

## The parallel backward kernel

For one group with weights `w_i = softmax(l)_i` and output `y_d = sum_i w_i v_id`, the gradients for an upstream `g` are

```text
grad_values[i, d] = w_i * g_d
grad_logits[i]    = w_i * sum_d g_d * (v_id - y_d)
```

The existing `pool_backward` computes them in one thread: the maximum, the denominator, the output row `y` in a 128 entry array, then one pass over the items that writes both gradients.

`pool_backward_adaptive` keeps the grid of the adaptive forward kernel: one block of 256 threads per group, the warp path while the group is no longer than the switch `pool` uses for its width, and the block path above it. It runs in three phases.

1. Weights. The same code as the forward kernel: the maximum, the unnormalized weights in shared memory, the denominator, the division. The forward's warp and block code for this phase moves into `__device__` functions that both kernels call, so the forward's arithmetic does not change.
2. The output row. The same accumulation as the forward, through `accumulate_slots`. On the warp path the butterfly across slots leaves every lane with `y` for its own columns. On the block path the warp partials go through shared memory as in the forward, and after the column sums are formed they stay in shared memory for every thread to read, with a `__syncthreads` between the writing of `y` and phase 3. In `double`, before any cast, this `y` is the adaptive forward's output, computed by the same code in the same order.
3. The gradients. Lanes map to columns exactly as in the accumulation: `R` lanes share a row, each lane holds up to four columns `d`, `d + R`, `d + 2R` and `d + 3R`, and the item slots are spread over one warp or over all 8. Each lane loads `g` for its columns once. For each item of its slot it writes `grad_values` for its columns and adds `g_d * (v_id - y_d)` over its columns. A butterfly over the `R` lanes of the row, with offsets from `R/2` down to 1 so that it never leaves the row, then gives every one of them the whole sum, and the first lane of the row writes `grad_logits`. This runs the other way from `accumulate_slots`, whose offsets go from `R` up to 16 and combine rows. The loop over items runs the same number of times in every lane of a warp, with lanes that have no item adding 0, so every lane takes part in every shuffle.

Shared memory holds `min(N, 4096)` weights, 8 rows of `D` partial sums, the `D` entries of `y` and 8 slots for warp results, all `double`. At the bounds that is 42048 bytes, still under the 48 KiB a launch may request without opting in.

Choices that carry over or change:

1. The backward recomputes `y` and the weights instead of reading saved values. The private `_backward` operation takes the original inputs and nothing else, and its schema, its autograd registration and its admission stay as they are. Saving the output, or the maximum and the denominator as [FlashAttention](https://doi.org/10.52202/068431-1189) saves its normalizer, would cut the recomputation but change the boundary between Python and native code, and that is a later item if the study shows the recomputation matters.
2. The dot product stays centered, `g_d * (v_id - y_d)`, as in the existing kernel and the CPU reference. Summing `g_d * v_id` and subtracting `<g, y>` once would save one subtraction per entry, but near magnitude 1000 the two sums cancel and the result would leave the float64 tolerance that the endpoint tests hold.
3. Every exponential, sum and product stays in `double` with one cast at the end, and the build keeps `--fmad=false`.
4. The order of the dot product changes. The existing thread adds columns in index order. The new kernel adds up to four columns in a lane and then combines lanes in a fixed tree. The two can differ in the last bits of a `double`.
5. No atomics and fixed reduction trees, so the same inputs give the same bytes on every run.
6. Every item belongs to exactly one group once admission has accepted the offsets, so the kernel writes every entry of both gradients once. The host still allocates both with `zeros_like`, as the existing path does, so the two paths differ only in their kernels.
7. A group of one item has weight exactly 1, so `y` equals its row, every centered difference is exactly 0 and `grad_logits` is exactly 0 on both paths.
8. JVP and double backward keep their one thread per group kernels in this work. Only their admission can switch.

## How each path is selected

Two variables join `RAGGED_POOL_CUDA_FORWARD`. Each is read once when the library loads, and an unknown value is refused at the first call that needs it.

1. `RAGGED_POOL_CUDA_ADMISSION`, unset or `parallel` for the new check and `serial` for the single thread check. It applies to every operation that admits contents, `_forward_study` included, and to the tangent check.
2. `RAGGED_POOL_CUDA_BACKWARD`, unset or `adaptive` for the new kernel and `existing` for `pool_backward`. It applies to `_backward`, so to every route that differentiates `pool`.

Until the study below had run, an unset variable selected `serial` and `existing`, and `RAGGED_POOL_CUDA_FORWARD` selected the existing kernel. The rule under [The default](#the-default) decided that the defaults change, as the Results below say.

The study and the new tests need both paths in one process, so four private operations take the choice as an argument:

```text
ragged_pool_cuda::_route_forward(Tensor values, Tensor logits, Tensor offsets,
                                 int admission, int kernel) -> Tensor
ragged_pool_cuda::_route_backward(Tensor grad_output, Tensor values, Tensor logits, Tensor offsets,
                                  int admission, int kernel) -> (Tensor, Tensor)
ragged_pool_cuda::_admission_study(Tensor values, Tensor logits, Tensor offsets, Tensor? grad_output,
                                   int admission, int repeats) -> Tensor
ragged_pool_cuda::_backward_study(Tensor grad_output, Tensor values, Tensor logits, Tensor offsets,
                                  int kernel, int switch_length, int repeats) -> (Tensor, Tensor, Tensor)
```

`admission` is 0 for the serial check and 1 for the parallel one. `kernel` is 0 for the existing kernel and 1 for the adaptive one, which uses the switch `pool` uses for the width. `_route_forward` and `_route_backward` do exactly what `pool` and `_backward` do with those choices. `_admission_study` checks the metadata once, then `repeats` times synchronizes the stream outside the timed span, reads the host clock, runs the whole admission as a call runs it, from the status allocation to the last check, and reads the clock again. It returns those host times in microseconds. `_backward_study` admits once, then times `repeats` launches of the chosen backward kernel with event pairs behind the same stream hold `_forward_study` uses, and returns both gradients and the times. None of the four has an autograd formula or a fake rule, because they exist for the study and the tests. `_forward_study` keeps its schema, so the three forward runs can be repeated as they were.

## Checks before any timing

The admission check:

1. The whole CUDA suite with no `RAGGED_POOL_CUDA_` variable, and again with `RAGGED_POOL_CUDA_ADMISSION=parallel`. Every existing refusal test runs on the parallel path in the second run.
2. A new test that sends each refusing content input through `_route_forward` and `_route_backward` with both admissions and requires the same error message. It covers every bad offset list and bad value of the existing tests, faults in the first, a middle and the last block of a grid of more than one block, inputs right at 2048 and 2049 items where the grid grows from one block to two, and inputs with two kinds of fault at once.
3. A forward call on the parallel path under `torch.cuda.set_sync_debug_mode("warn")`, which must warn exactly once. In the installed `torch==2.9.1+cu128`, `c10/cuda/CUDAFunctions.h` makes `memcpy_and_sync` warn in that mode, so the one warning is the four byte copy. The mode only sees synchronizations that pass through those functions, so the profiler timeline below is the independent check that no other wait remains.

The backward kernel:

1. The whole CUDA suite with no variable and with `RAGGED_POOL_CUDA_ADMISSION=parallel`, `RAGGED_POOL_CUDA_FORWARD=adaptive` and `RAGGED_POOL_CUDA_BACKWARD=adaptive` together. The existing float64 `gradcheck` runs on both.
2. New tests that compare both gradients of the adaptive backward with float64 autograd of the CPU reference on the fourteen study shapes and on generated batches around every switch, inside the documented tolerances, float32 `rtol=2e-4, atol=2e-6` and float64 `rtol=2e-10, atol=2e-12`. A float64 `gradcheck` with finite differences runs through `_route_backward` on groups on both sides of the switch. Two launches on the same inputs must give identical bytes.

A sanitizer or accuracy finding in either set of checks stops the work until the project's author has reviewed it.

## Study protocol

Everything in this section is fixed before the first timing run.

1. Environment. As in the forward study: Windows x64, CPython 3.11.8, `torch==2.9.1+cu128`, CUDA 12.8.1 with NVCC 12.8.93, MSVC 19.44, `sm_89` only, the RTX 4090 in this machine, unlocked clocks. A new script, `examples/complete_call_study.py`, checks the same environment and the same installed wheel the forward study checks.
2. Sharing the machine. The run marks the machine as busy in a lock file, which the other heavy jobs on it check by agreement before they start, and it starts only with no game on the card. It times beside the ordinary load of a working desktop and records the card's load with every sample: after each sample's second clock read, outside the timed span, the script reads utilization and memory in use through NVML, which the driver installs, called through `ctypes` because the acceptance environment holds no `pynvml`, and stores them beside the sample. It also keeps the five `nvidia-smi` readings before the start and one reading before and after every case. NVML's utilization is the share of a recent sampling period, not of the sample itself, and the record says so.
3. Data. Seed 72001 and the draw order of the forward study. The fourteen shapes are drawn first and in that study's order, so each gets the values and logits it had there, which the script checks by `data_sha256`. The upstream gradient the CPU study also draws, which the forward study left unused, is the upstream gradient here. Everything is drawn on the CPU and copied to `cuda:0` once.
4. Correctness first. Every route's output and gradients are compared with float64 math on the CPU inside the tolerances above before any timing, and the output of every timed block is checked again. A failed comparison stops the run.
5. Routes.
   - `O`, the old route and today's default: the serial check and the existing forward kernel, and in backward the serial check of the inputs and the upstream gradient and `pool_backward`.
   - `P`, the new route: the parallel check and the adaptive forward kernel with the switch `pool` uses, and in backward the parallel check and `pool_backward_adaptive` with the same switch.
   - `C`, the eager composition of the forward study, with its one `.item()` check of the forward inputs and autograd through its operations. It does not check the upstream gradient.
6. Complete forward call, for `O`, `P` and `C`. As in the forward study: synchronize, read `time.perf_counter_ns`, one call, synchronize, read the clock, in inference mode. `O` and `P` call `_route_forward`.
7. Forward plus backward step, for `O`, `P` and `C`. The inputs are leaf tensors that require gradients. Synchronize, read the clock, compute the output, call `torch.autograd.grad` with the drawn upstream gradient for both `values` and `logits`, synchronize, read the clock. `O` and `P` go through an `autograd.Function` in the script whose forward calls `_route_forward` and whose backward calls `_route_backward`, so all three routes pay for autograd. The public `pool` goes through `torch.library.register_autograd` instead, and the record names that difference.
8. Admission, for the serial and the parallel check of the forward inputs, through `_admission_study`.
9. Backward kernel only, for `B0`, the existing backward kernel, and `B1`, the adaptive one, through `_backward_study`.
10. Repeats. For each scope, 20 warmups per route and shape, then 5 rounds in a rotated order with 50 samples per route in each round, so 250 samples per route, shape and scope, reported as the median with the 5th and 95th percentiles. Garbage collection is off while timing, with one intraop and one interop thread.
11. Timelines. On Full batch float32, after the warmups, the PyTorch profiler records three forward plus backward steps of each route with CPU and CUDA activity, and the script saves one Chrome trace per route under `evidence`. Its summary in the record names, for each step, the memset, the check kernel, the device to host copy, the host's wait in `cudaStreamSynchronize`, the forward and backward kernels, and the host time between them. This follows the idea of [TaxBreak](https://doi.org/10.1109/ispass69572.2026.00014) (ISPASS 2026), which splits host visible overhead into framework, library and launch time, though here with the PyTorch profiler and not its tooling. The profiler reads CUDA activity without the performance counters, so it needs no change to this machine. If a trace holds no CUDA activity, the record says so and the study goes on without it.
12. Profile. Nsight Compute only if the counter permission is already on, and the record says whether it was.
13. Output. A new JSON file under `evidence` with its own schema, and the three traces beside it. No existing evidence file changes.

## Predictions

These rest on seven assumptions, numbered so that a miss can be traced to one of them.

1. Outside its kernel, a native call costs a fixed host time near 30 microseconds plus the serial scan at about 37 nanoseconds per item read in float32 and 41 in float64.
2. About 16 microseconds of that fixed time is admission: the status allocation, the launch, the copy and the wait. The rest is the Python call, the metadata checks, the output, the forward launch and the final synchronization.
3. The parallel check costs the fixed part of assumption 2. When the grid has more than one block it adds about 2 microseconds for the memset and the device time of the grid: every item read at 1.5 TB/s, and three double operations per item at 2 per clock on each of 128 SMs at 2865 MHz. That device time is about 3.6 microseconds for Full batch float32, 5.0 for Full batch float64 and under 1 for the shapes of the CPU study.
4. The adaptive backward kernel costs two to three times the adaptive forward kernel on the same shape, because it repeats the forward and then walks every row again with about twice the double work and a reduction across lanes for each row. A single long group stays on one SM, so the 4096 by 128 float64 group takes about 0.7 milliseconds.
5. The existing backward kernel costs two to three times the existing forward kernel, since one thread walks the logits of its group four times and the values twice, where the forward walks the logits three times and the values once.
6. Autograd through the composition adds about 250 to 350 microseconds to its forward call, mostly host time for about ten autograd nodes and twenty small kernels, nearly the same at every shape here. No record measures this yet, and of the seven it is the one I trust least.
7. A step through autograd adds about 60 microseconds of host time to each native route, for the script's `autograd.Function`, the graph and the call to `torch.autograd.grad`.

The notation is the forward study's. `P < O` means the median of `P` is more than 10 percent below the median of `O`. `P ≈ O` means the two medians are within 10 percent of the smaller one. A chain holds when every pair it implies holds, judged in twentieths of a microsecond as before. The first name in each chain is the predicted winner.

### Complete forward call

| Case | Prediction | Admission share, `O` | Admission share, `P` |
| --- | --- | --- | --- |
| Empty batch | `P ≈ O < C` | 34 to 65 | 34 to 65 |
| Empty groups | `P ≈ O < C` | 23 to 54 | 23 to 54 |
| Singletons | `P < O < C` | 54 to 85 | 21 to 52 |
| Many short | `P < O < C` | 77 to 100 | 24 to 55 |
| Balanced | `P < C < O` | 78 to 100 | 21 to 52 |
| Skewed | `P < C < O` | 17 to 48 | 7 to 29 |
| One long | `P < C < O` | 15 to 46 | 5 to 22 |
| Wide | `P < C < O` | 66 to 97 | 21 to 52 |
| Full batch float32 | `P < C < O` | 82 to 100 | 25 to 56 |
| Full batch float64 | `P < C < O` | 82 to 100 | 28 to 59 |
| One full group | `P < C < O` | 28 to 59 | 3 to 16 |
| Narrowest full batch | `P < O < C` | 75 to 100 | 24 to 55 |
| Skewed full batch | `P < C < O` | 25 to 56 | 2 to 12 |
| Widest singletons | `P < O ≈ C` | 80 to 100 | 25 to 56 |

The admission share is the median of the admission scope divided by the median of the complete call, for the same route and shape, in percent. A share prediction holds when the measured share falls inside its range, ends included. The ranges come from a model. For `O`, admission is 16 microseconds plus the serial scan of assumption 1, divided by the median complete call of `E` in the third forward run. For `P`, admission is 16 microseconds plus the memset and device time of assumption 3 where the grid has more than one block, and the complete call is 38 microseconds, which is what that run's Empty groups call took outside its kernel, plus the same memset and device time, plus the kernel time of `A` in that run. An empty batch launches no forward kernel, so there `P` is taken as the old call's 32.6 microseconds. Each range is the model plus or minus 15 points where the model gives 25 percent or more, and from half to double where it gives less, rounded outward and kept inside 0 to 100.

The reasons, case by case.

1. Empty batch and Empty groups. Both routes make the same enqueues, because a grid of one block needs no memset, and neither has work for a kernel to speed up. The composition still issues its dozen operations and its `.item()`.
2. Singletons, Many short and Narrowest full batch. The old route still pays the serial scan for 1281 to 8833 items, 50 to 330 microseconds, so the new route, near 45 microseconds, wins clearly. The old route stays under the composition's 0.6 to 0.7 milliseconds, as it did in all three forward runs.
3. Balanced, Wide, both Full batches and Widest singletons. The new route's complete call is the fixed host time, the parallel check and a kernel of 5 to 12 microseconds, so 45 to 55 microseconds, while the composition needs 0.6 to 0.7 milliseconds. Admission stays about 35 to 45 percent of the new call by the model, because most of a call this short is the launch, the copy and the wait.
4. Skewed, One long, One full group and Skewed full batch. One long group decides the kernel, 89 to 339 microseconds, so admission falls to a small share of the new call, and the call still finishes well before the composition. On the old route the existing kernel's 2 to 29 milliseconds join the scan.
5. Widest singletons, `O ≈ C`. The old route and the composition met there in all three forward runs, within the band twice and about 15 percent apart once.

### Forward plus backward step

| Case | Prediction |
| --- | --- |
| Empty batch | `P ≈ O < C` |
| Empty groups | `P ≈ O < C` |
| Singletons | `P < O < C` |
| Many short | `P < O ≈ C` |
| Balanced | `P < C < O` |
| Skewed | `P < C < O` |
| One long | `P < C < O` |
| Wide | `P < C < O` |
| Full batch float32 | `P < C < O` |
| Full batch float64 | `P < C < O` |
| One full group | `P < C < O` |
| Narrowest full batch | `P < O < C` |
| Skewed full batch | `C < P < O` |
| Widest singletons | `P < C < O` |

The step times below come from the assumptions at the middle of each range: a backward call costs the fixed host time of a forward call, its own admission and a kernel of 2.5 times the forward kernel, the composition's backward adds 300 microseconds, and a native step adds 60.

1. The old route pays the serial scan twice, the second time over the upstream gradient as well, and the existing backward kernel walks the logits of each group four times and the values twice in one thread. On One full group I expect about 0.14 seconds for one step.
2. The new route pays two short admissions, two short kernels and the autograd overhead, so about 0.15 to 0.18 milliseconds on every shape whose groups are short, and about 0.13 on Empty batch.
3. One full group and Skewed full batch are where the new route's lead over the composition shrinks or ends. One block of 256 threads computes the whole backward of one group of about 4000 rows with 128 columns on one SM. By assumption 4 that is about 0.61 milliseconds for the float64 group of One full group, whose adaptive forward kernel took 246 microseconds, and about 0.85 for the float32 group of Skewed full batch, whose kernel took 339. The new step then comes to about 1.0 milliseconds on One full group against about 1.17 for the composition, and to about 1.33 on Skewed full batch against about 1.09, where the composition, which spreads its work over the whole card, finishes first. This is the cost the forward note already named for not splitting one group across blocks, and here it decides the result.
4. Many short and Narrowest full batch sit near the line between the old route and the composition. By assumptions 1, 5, 6 and 7 the old route's step comes to about 0.89 milliseconds on Many short against about 0.93 for the composition, inside the band, and to about 0.83 on Narrowest full batch against about 0.92, just past the band.

### Backward kernel only

`B1 ≈ B0` on Empty groups and Singletons, where both kernels have almost nothing to do and the launch decides the time. `B1 < B0` on the other eleven shapes where a kernel runs. Empty batch launches no backward kernel and has no prediction.

### The numbers themselves

1. Two launches of `B1` on the same inputs give identical bytes on every shape.
2. On every float32 shape, `B0` and `B1` give identical bytes for both gradients. Both work in `double` and cast once. They sum the denominator and the dot product in different orders, which moves the last bits of a `double`, as the float64 outputs of the two forward kernels already differ by up to 5.6e-16. A cast to float32 hides a difference that small unless the exact value lies that close to a float32 rounding boundary, and the identical float32 outputs of the two forward kernels in all three runs suggest that is rare at these sizes.
3. On every float64 shape, the largest difference between `B0` and `B1` in either gradient is below `1e-12`.
4. Every gradient of every route stays inside the documented tolerance of float64 math on the CPU.

### The default

`adaptive` and the new backward become the default only if the new route is no slower on every row with the suite passing both ways. The rows are the 28 medians of `P` above, the complete forward call and the step on each of the fourteen shapes. No slower can be read two ways, and which one decides has to be settled before the study runs, not after.

1. Exactly. `P` passes a row only when its median is below the median of `O`. On Empty batch and Empty groups both routes do the same work, so that is decided by chance, because host clock medians of equal work land on either side of each other.
2. With the band the predictions use. `P` passes a row unless `O < P` holds, so a median of `P` up to 10 percent above that of `O` still passes.

The record keeps both readings for every row. By the predictions above, `P` passes all 28 rows with the band, and passes the 24 rows of the other twelve shapes exactly, with no prediction for the four rows of the two empty shapes.

On December 4, before any timing, the project's author chose a third reading that joins the two. On the 24 rows of the twelve shapes that do work, `P` passes a row only when its median is at or below the median of `O`, so a tie passes and anything slower fails. On the four rows of Empty batch and Empty groups, where both routes do the same work, `P` passes when its median is at most 10 percent above the median of `O`, the upper side of the band of `P ≈ O`, and passes whenever it is faster, because a strict comparison of equal work only measures chance. Both compare whole twentieths of a microsecond, as the chains do. The record stores this reading beside the other two for every row, counts the rows it passes, and it alone decides the default.

### Where I expect a miss to come from

1. The admission shares rest on assumption 2, which no record measures. If the launch, the copy and the wait take 10 microseconds and not 16, every share of the new route falls by about a third and several land below their range.
2. The step on One full group, `P < C`, and on Skewed full batch, `C < P`. Both rest on assumption 4 for one long group on one SM. At 3 times the forward kernel One full group moves to `P ≈ C`, and at 2 times Skewed full batch moves to `P ≈ C`.
3. The step on Many short, `O ≈ C`, and on Narrowest full batch, `O < C`, rests on assumptions 1 and 6. A difference of 50 microseconds in the composition's backward moves either one across the band, and so does a serial scan at the second forward run's 40 nanoseconds per item, which adds about 30 microseconds to the old step on Narrowest full batch.
4. Empty batch and Empty groups, `P ≈ O`, can fail by the scatter between rounds that already moved the first forward run's Empty groups by 11 percent.
5. Numbers item 2. Any value of either gradient whose exact result lies near a float32 rounding boundary can round differently, and then the bytes of `grad_values` or `grad_logits` differ there. `grad_logits` is the more likely, because a dot product that nearly cancels has a small result, and the last bits of a `double` matter more to a small result.

## Limits

The study will measure one card in one machine with one driver, one toolkit, the bounded sizes of the companion and the timing method above, beside the ordinary load of a working desktop. It says nothing about other GPUs, other sizes or a general speed advantage, and the companion still claims none. The contract's bounds and errors stay as they are. JVP and double backward keep one thread per group. No existing results file changes and no example route is added. The CPU wheel, the pin and `NOTICE` stay as they are. A Compute Sanitizer run of the new kernels needs the elevated helper and the project's author at the machine, and it waits until the kernels exist.

## Results

The study ran once, on December 15, 2026 from 09:18 UTC, from `examples/complete_call_study.py` at revision f008078. Its record is [evidence/complete-call-study-windows-sm89-20261215.json](evidence/complete-call-study-windows-sm89-20261215.json), with one Chrome trace per route beside it under the names the record gives. The predictions above were committed in 74e58f0 and the reading of no slower in 11ea9f6 and f008078, all before the run. The record names the RTX 4090 with driver 621.47 and 128 SMs, whose clocks read 2865 MHz for the SMs and 10701 MHz for memory, in P0, before and after every case. The build log of the same run shows the whole CUDA suite passing five times before the study started, 1319 passed and 4 skipped each time: with no `RAGGED_POOL_CUDA_` variable, with each of the three variables of this note alone, and with all three together. The script found no setting that opens the card's performance counters to every user, and `ncu` was not on PATH, so no Nsight Compute profile ran.

The record counts 66 of the 73 predictions as held: the forward call chain on 13 of 14 shapes, the step chain on 13 of 14, the backward kernel chain on 12 of 13, the admission share on 24 of 28, and all four predictions about the numbers. Each miss is named below.

### What the measurement stood on

The run timed beside the ordinary load of a working desktop, as the protocol says. The five utilization readings before the start were 33, 12, 18, 28 and 13 percent. The readings taken after each complete call and step sample ran from 22 to 100 percent, with a median of 89 and 5603 to 5624 MiB in use, but NVML counts the study's own kernels in that share, so these readings cannot separate the desktop's work from the study's.

The single thread check read items more slowly on long scans than the forward runs did. On every shape whose serial check took under about 1.5 milliseconds, it spent 38 to 42 nanoseconds per item, near assumption 1. On every shape whose check took 2 milliseconds or more, Skewed, One long, Wide, both Full batches, One full group and Skewed full batch, it spent 61 to 87, and the old route's complete call took 1.3 to 2.0 times what the existing kernel's complete call took on the same shape in the third forward run. The SM clock read 2865 MHz at every reading, so the clock did not fall. The record does not show the cause. A kernel that runs for milliseconds while the desktop's own GPU work shares the card would give this pattern, but nothing here tests that. It changes the old route's times and not the new route's, whose parallel check had a median between 12.7 and 29.8 microseconds on every shape.

Backward kernel times fall on steps of about 1.02 microseconds, as kernel times did in the forward study, so below about 10 microseconds two medians one step apart already differ by more than 10 percent.

### Complete forward call

Microseconds, the median with the 5th and 95th percentiles in brackets.

| Case | O | P | C | Predicted | Result |
| --- | --- | --- | --- | --- | --- |
| Empty batch | 31.4 (30.0 to 52.2) | 30.9 (29.7 to 41.7) | 363.9 (334.8 to 739.4) | `P ≈ O < C` | held |
| Empty groups | 44.0 (39.8 to 335.6) | 44.0 (40.1 to 125.1) | 377.1 (350.1 to 1056.6) | `P ≈ O < C` | held |
| Singletons | 88.8 (86.8 to 377.0) | 44.2 (40.1 to 120.5) | 625.5 (585.4 to 1253.8) | `P < O < C` | held |
| Many short | 414.4 (395.3 to 1187.1) | 51.1 (45.0 to 189.1) | 681.3 (604.0 to 1822.0) | `P < O < C` | held |
| Balanced | 1772.0 (1463.8 to 3076.6) | 69.2 (47.0 to 119.5) | 658.9 (593.6 to 1788.1) | `P < C < O` | held |
| Skewed | 4950.4 (3725.2 to 6986.3) | 131.2 (126.7 to 275.8) | 687.5 (620.9 to 1781.6) | `P < C < O` | held |
| One long | 14459.8 (11583.1 to 18541.8) | 175.5 (168.3 to 487.5) | 812.8 (755.2 to 1995.4) | `P < C < O` | held |
| Wide | 4868.9 (3265.4 to 7729.1) | 50.8 (46.2 to 80.5) | 617.5 (571.2 to 1042.4) | `P < C < O` | held |
| Full batch float32 | 34203.2 (29668.4 to 40871.6) | 49.3 (46.0 to 96.9) | 645.9 (598.8 to 1680.7) | `P < C < O` | held |
| Full batch float64 | 44508.4 (36757.6 to 53101.4) | 48.5 (44.9 to 72.1) | 635.3 (597.9 to 1612.5) | `P < C < O` | held |
| One full group | 97899.8 (94116.2 to 113438.0) | 329.3 (323.6 to 798.4) | 846.0 (789.5 to 2109.1) | `P < C < O` | held |
| Narrowest full batch | 402.3 (385.9 to 1049.9) | 47.0 (44.0 to 211.8) | 707.8 (591.6 to 1947.9) | `P < O < C` | held |
| Skewed full batch | 78038.6 (74530.4 to 90394.4) | 395.0 (378.3 to 901.3) | 754.2 (700.0 to 2009.0) | `P < C < O` | held |
| Widest singletons | 717.0 (707.3 to 1731.2) | 47.4 (43.9 to 75.6) | 629.2 (587.4 to 1215.4) | `P < O ≈ C` | missed `O ≈ C` |

The new route's median is below the old route's on all twelve shapes that do work, from 2.0 times on Singletons to 918 times on Full batch float64, and below the composition's on all fourteen, from 1.9 times on Skewed full batch to 15 times on Narrowest full batch. Its complete call stays between 30.9 and 395.0 microseconds on every shape, where the old route's runs from 31.4 microseconds to 97.9 milliseconds.

The admission share is the median of the admission scope over the median of the complete call, for the same route and shape, in percent.

| Case | Serial check | Parallel check | Share `O` | Predicted | Share `P` | Predicted |
| --- | --- | --- | --- | --- | --- | --- |
| Empty batch | 12.9 (12.4 to 27.8) | 12.9 (12.4 to 27.9) | 41.0 | 34 to 65 | 41.6 | 34 to 65 |
| Empty groups | 12.7 (12.3 to 27.4) | 12.7 (12.3 to 27.3) | 28.9 | 23 to 54 | 28.9 | 23 to 54 |
| Singletons | 62.1 (61.7 to 300.6) | 13.2 (12.6 to 174.9) | 70.0 | 54 to 85 | 29.8 | 21 to 52 |
| Many short | 382.5 (363.8 to 982.6) | 29.8 (15.9 to 212.1) | 92.3 | 77 to 100 | 58.2, missed | 24 to 55 |
| Balanced | 1438.8 (1359.6 to 3359.8) | 25.2 (15.4 to 52.6) | 81.2 | 78 to 100 | 36.4 | 21 to 52 |
| Skewed | 2065.4 (1350.7 to 3636.0) | 21.9 (15.2 to 74.2) | 41.7 | 17 to 48 | 16.7 | 7 to 29 |
| One long | 5496.1 (2951.1 to 7848.0) | 18.2 (15.1 to 37.1) | 38.0 | 15 to 46 | 10.4 | 5 to 22 |
| Wide | 5536.8 (2803.6 to 7527.6) | 17.1 (15.0 to 42.6) | 113.7, missed | 66 to 97 | 33.6 | 21 to 52 |
| Full batch float32 | 34304.3 (33366.7 to 40355.5) | 19.1 (16.1 to 45.4) | 100.3, missed | 82 to 100 | 38.8 | 25 to 56 |
| Full batch float64 | 45582.6 (43222.6 to 53284.9) | 20.1 (15.3 to 317.1) | 102.4, missed | 82 to 100 | 41.4 | 28 to 59 |
| One full group | 45917.3 (43450.3 to 53214.9) | 19.3 (15.2 to 39.8) | 46.9 | 28 to 59 | 5.9 | 3 to 16 |
| Narrowest full batch | 340.8 (340.5 to 736.1) | 16.6 (15.0 to 41.3) | 84.7 | 75 to 100 | 35.3 | 24 to 55 |
| Skewed full batch | 34600.3 (33479.6 to 41041.9) | 21.1 (16.1 to 49.3) | 44.3 | 25 to 56 | 5.3 | 2 to 12 |
| Widest singletons | 686.2 (675.8 to 1876.6) | 22.6 (15.4 to 45.7) | 95.7 | 80 to 100 | 47.6 | 25 to 56 |

The fixed part of an admission, the median on Empty batch and Empty groups where both checks read almost nothing, was 12.9 and 12.7 microseconds, below the 16 of assumption 2. The ranges for `P` still held on 13 of 14 shapes, since they were wide enough to absorb a fixed part about 3 microseconds lower.

### Forward plus backward step

| Case | O | P | C | Predicted | Result |
| --- | --- | --- | --- | --- | --- |
| Empty batch | 184.9 (169.2 to 299.4) | 187.8 (170.6 to 384.8) | 587.2 (540.0 to 994.7) | `P ≈ O < C` | held |
| Empty groups | 234.8 (200.6 to 839.5) | 234.3 (199.8 to 740.5) | 636.2 (557.4 to 1240.3) | `P ≈ O < C` | held |
| Singletons | 390.4 (339.6 to 935.3) | 268.1 (214.9 to 584.9) | 1148.3 (1012.1 to 2359.4) | `P < O < C` | held |
| Many short | 1084.4 (1010.7 to 2525.0) | 298.6 (225.7 to 811.8) | 1264.5 (1055.5 to 2774.4) | `P < O ≈ C` | missed `O ≈ C` |
| Balanced | 3775.1 (3131.5 to 5676.0) | 250.4 (218.5 to 626.7) | 1228.4 (1043.1 to 2816.4) | `P < C < O` | held |
| Skewed | 14321.0 (11760.8 to 18408.0) | 406.0 (369.6 to 850.2) | 1186.0 (1045.7 to 2486.3) | `P < C < O` | held |
| One long | 38427.1 (34988.2 to 48415.2) | 673.4 (655.2 to 1336.9) | 1477.6 (1343.5 to 2867.7) | `P < C < O` | held |
| Wide | 11251.0 (7381.1 to 15805.6) | 259.2 (229.6 to 683.7) | 1198.4 (1036.6 to 2356.6) | `P < C < O` | held |
| Full batch float32 | 69235.3 (64106.8 to 82337.6) | 258.9 (226.6 to 897.0) | 1266.8 (1071.1 to 2634.0) | `P < C < O` | held |
| Full batch float64 | 88995.9 (79686.3 to 105764.7) | 248.9 (215.2 to 672.9) | 1251.0 (1060.3 to 2740.4) | `P < C < O` | held |
| One full group | 269738.3 (255707.2 to 300438.2) | 1402.9 (1253.5 to 3362.9) | 1647.2 (1395.0 to 3151.7) | `P < C < O` | held |
| Narrowest full batch | 960.7 (899.7 to 2163.3) | 266.8 (228.6 to 860.8) | 1187.2 (1062.5 to 2495.1) | `P < O < C` | held |
| Skewed full batch | 228463.2 (217385.2 to 256979.8) | 1989.3 (1615.0 to 3549.3) | 1642.7 (1295.9 to 2944.6) | `C < P < O` | held |
| Widest singletons | 2614.6 (2234.5 to 4118.1) | 268.0 (225.5 to 875.7) | 1324.7 (1050.8 to 2456.3) | `P < C < O` | held |

The new route's step is below the old route's on all twelve shapes that do work, from 1.5 times on Singletons to 358 times on Full batch float64. The composition finished first on one shape, Skewed full batch, at 1642.7 against 1989.3 microseconds, which `C < P < O` predicted. There one block computes the backward of a group of 3969 rows of 128 columns on one SM, the cost the forward note named for not splitting a group across blocks. On One full group the composition took 17 percent longer than the new route, as `P < C` predicted.

### Admission and the backward kernel alone

The serial and parallel check of the forward inputs are in the share table above. The two backward kernels, timed with event pairs:

| Case | B0 | B1 | Predicted | Result |
| --- | --- | --- | --- | --- |
| Empty batch | 2.0 (1.0 to 14.3) | 2.0 (1.0 to 12.4) | no kernel runs |  |
| Empty groups | 4.1 (3.1 to 36.0) | 4.1 (3.1 to 35.3) | `B1 ≈ B0` | held |
| Singletons | 7.2 (6.1 to 45.8) | 6.1 (5.1 to 36.9) | `B1 ≈ B0` | missed `B1 ≈ B0` |
| Many short | 18.4 (17.4 to 35.3) | 14.8 (6.1 to 80.4) | `B1 < B0` | held |
| Balanced | 187.4 (186.4 to 532.8) | 12.3 (11.3 to 52.5) | `B1 < B0` | held |
| Skewed | 8018.4 (6052.3 to 9951.6) | 175.1 (175.1 to 638.2) | `B1 < B0` | held |
| One long | 19495.4 (17540.7 to 24592.8) | 411.6 (410.6 to 880.3) | `B1 < B0` | held |
| Wide | 1159.7 (1053.2 to 2500.4) | 19.5 (18.4 to 22.7) | `B1 < B0` | held |
| Full batch float32 | 631.8 (629.8 to 1366.3) | 16.4 (15.4 to 40.1) | `B1 < B0` | held |
| Full batch float64 | 483.9 (472.1 to 1353.0) | 13.3 (12.3 to 153.9) | `B1 < B0` | held |
| One full group | 119596.5 (115998.3 to 139230.4) | 908.8 (849.9 to 2064.1) | `B1 < B0` | held |
| Narrowest full batch | 46.1 (45.1 to 47.1) | 6.1 (5.1 to 39.0) | `B1 < B0` | held |
| Skewed full batch | 110496.2 (106213.1 to 127674.9) | 1406.5 (1151.0 to 2532.6) | `B1 < B0` | held |
| Widest singletons | 25.6 (25.6 to 27.6) | 6.1 (5.1 to 44.0) | `B1 < B0` | held |

`B1` is faster on all eleven shapes where `B1 < B0` was predicted, from 1.2 times on Many short to 132 times on One full group, where one thread walked 4096 rows of 128 columns alone and 256 threads now share them.

### Timelines

The profiler recorded three steps of each route on Full batch float32. It adds its own cost to every launch, so its spans run longer than the timed medians, and its parts say more than its spans.

1. `O`. The two serial checks of each step, one in the forward call and one in the backward call, took 64.6 to 79.9 milliseconds of device time together, 86 to 96 percent of each span. The existing forward kernel took about 0.31 milliseconds and the existing backward about 0.68.
2. `P`. Device work took 32.9 to 39.6 microseconds of spans of 355 to 2087: the two parallel checks 7.8 to 9.5 together, two memsets under 1.1, two copies of the four byte status 1.7 to 3.3, the adaptive forward 6.3 to 8.7 and the adaptive backward 13.2 to 13.6. For the rest of each span the device sat idle while the host launched work, waited on the copies and ran the autograd machinery. One parallel check is therefore about 4 to 5 microseconds of the 19.1 microsecond admission measured on this shape, and the launch, the copy and the wait make up the rest.
3. `C`. Each step launched 77 kernels and 5 memsets, with 124 to 132 microseconds of device time in spans of 1.8 to 2.7 milliseconds, so the device sat idle for most of the composition's step as well.

### The misses and their reasons

1. The admission share of `P` on Many short, 58 percent against 24 to 55. The parallel check's median there was 29.8 microseconds, with round medians of 33.4, 31.0, 24.4, 42.1 and 22.9, while on Narrowest full batch, with 8321 items against 8833 and the same grid of five blocks, the same check held round medians of 15.7 to 20.2. Not explained.
2. The admission share of `O` on Wide, Full batch float32 and Full batch float64, 113.7, 100.3 and 102.4 percent against 66 to 97, 82 to 100 and 82 to 100. In all three the median of the admission scope came out above the median of the complete call that contains it. The two medians come from separate scopes of the same case, the admission scope timed after the complete call and the step, and the serial check did not run at the same speed in both. On Wide its 5th and 95th percentiles were 2.8 and 7.5 milliseconds. On Full batch float64 all five rounds of the admission scope had medians of 45.3 to 46.2 milliseconds, above the complete call's median of 44.5, whose rounds ran from 43.4 to 45.5. Why the serial check ran slower in its own scope is not explained. A range that ends at 100 for a ratio of two medians measured apart was a mistake in the model, because scatter alone can cross it.
3. `O ≈ C` on the forward call of Widest singletons, 717.0 against 629.2 microseconds, 14 percent apart. The serial check spent 40.5 nanoseconds per item there, about 9 percent above the 37 of assumption 1, which by itself moves the old call from the model's 646 microseconds to about 704. The three forward runs had put the two routes within the band twice and about 15 percent apart once, and this run, 14 percent apart, resembles the one that missed.
4. `O ≈ C` on the step of Many short, 1084.4 against 1264.5 microseconds, where the composition was 17 percent slower. Assumption 6 put autograd through the composition at 250 to 350 microseconds. The step minus the complete call of `C` came to 583 microseconds on Many short and 479 to 888 on the twelve shapes that do work, against 223 and 259 on the two empty shapes. The assumption trusted least was low by about half, which reason 3 of the list of expected misses named for this row.
5. `B1 ≈ B0` on Singletons, 6.1 against 7.2 microseconds, one step of the event timer apart, which is 18 percent at this size. 93 of the 250 samples of `B0` read 7.2 and 131 of `B1` read 5.1 or 6.1. The prediction took the launch to decide a kernel with almost nothing to do. A group of one row still makes the existing kernel's single thread read its logit and its 8 values in several dependent passes, while the adaptive kernel spreads the 8 columns over lanes, which would account for one step, but no profile measured it. On Empty groups, with no rows at all, the two tied at 4.1.

### The numbers themselves

All four held. Two launches of `B1` on the same inputs gave identical bytes on every shape. On every float32 shape `B0` and `B1` gave identical bytes for both gradients. On the float64 shapes their largest difference in either gradient was 5.8e-15, below `1e-12`. Every check before timing and every timed block stayed inside the documented tolerance of float64 math on the CPU.

### The default decided

| Case | Forward call, `O` | Forward call, `P` | Passes | Step, `O` | Step, `P` | Passes |
| --- | --- | --- | --- | --- | --- | --- |
| Empty batch | 31.45 | 30.90 | yes | 184.85 | 187.80 | yes |
| Empty groups | 43.95 | 43.95 | yes | 234.85 | 234.35 | yes |
| Singletons | 88.75 | 44.25 | yes | 390.35 | 268.15 | yes |
| Many short | 414.40 | 51.10 | yes | 1084.40 | 298.65 | yes |
| Balanced | 1772.00 | 69.20 | yes | 3775.05 | 250.45 | yes |
| Skewed | 4950.35 | 131.20 | yes | 14320.95 | 406.05 | yes |
| One long | 14459.80 | 175.50 | yes | 38427.05 | 673.35 | yes |
| Wide | 4868.85 | 50.75 | yes | 11251.00 | 259.25 | yes |
| Full batch float32 | 34203.25 | 49.30 | yes | 69235.30 | 258.85 | yes |
| Full batch float64 | 44508.40 | 48.50 | yes | 88995.85 | 248.90 | yes |
| One full group | 97899.75 | 329.30 | yes | 269738.35 | 1402.90 | yes |
| Narrowest full batch | 402.30 | 47.00 | yes | 960.70 | 266.80 | yes |
| Skewed full batch | 78038.55 | 395.05 | yes | 228463.25 | 1989.30 | yes |
| Widest singletons | 717.00 | 47.40 | yes | 2614.55 | 268.00 | yes |

Medians in microseconds, judged in twentieths. By the third reading the new route passes all 28 rows. It passes 26 of them by the exact reading as well. The two it does not pass exactly are the step on Empty batch, 187.80 against 184.85 microseconds, and the forward call on Empty groups, a tie at 43.95, both on shapes of equal work, where the third reading allows 10 percent. The suite passed with no variable and with all three variables together at the same revision. The condition for a new default therefore holds, and from the commit after this record an unset `RAGGED_POOL_CUDA_ADMISSION` selects `parallel` and an unset `RAGGED_POOL_CUDA_FORWARD` or `RAGGED_POOL_CUDA_BACKWARD` selects `adaptive`. `serial` and `existing` still select the old paths, which stay in the code and in the suite. JVP and double backward keep one thread per group, and their tangent check follows `RAGGED_POOL_CUDA_ADMISSION`. When the default was decided, no Compute Sanitizer run had covered the parallel check, the adaptive backward or the adaptive forward's rule for narrow rows. Two runs have covered all three since, and [Compute Sanitizer](#compute-sanitizer) below reports them.

### Compute Sanitizer

Compute Sanitizer 2025.1.0 ran on December 16 and December 20, 2026 against the installed build of 295a60d, the commit that made the new route the default. `cuda/csrc`, `cuda/src` and `cuda/tests` at c62b76b, the revision this section was written on, are the same as in that build. Both runs used `test_admission.py`, `test_backward_kernel.py`, `test_study_operations.py` and `test_forward_kernel.py`, 507 tests together, with `--target-processes all`. None of the three variables was set for the test process, so its public calls took the parallel check and the adaptive kernels.

| Run | Tool | Reported | Tests |
| --- | --- | --- | --- |
| December 16 | `memcheck` | 0 errors | 504 passed, 3 failed |
| December 16 | `racecheck` | 0 hazards, 0 errors, 0 warnings | 504 passed, 3 failed |
| December 20 | `synccheck` | 0 errors | 504 passed, 3 left out |

The same three tests failed under every tool on December 16:

1. `test_environment_switch_selects_the_public_admission_for_the_whole_process`
2. `test_environment_switch_selects_the_public_backward_for_the_whole_process`
3. `test_timelines_write_one_clean_new_trace_per_route`

All three read kernel launches from the PyTorch profiler, which could not start its CUDA tracing while a sanitizer tool was attached. The output of the third test holds the error, `CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED`, and the first two counted no launch of either kernel. The three pass without a tool in all five suite runs of this build, as the local log `cuda-check-295a60d-20261215-033938.log` shows. The December 20 run used `synccheck` alone, left the three out with `--deselect` and passed the other 504.

`synccheck` was started on December 16 as well. Its 507 tests ended the same way, 504 passed and 3 failed, but the tool had not exited at its 2400 second limit and was stopped before it wrote a summary. The December 20 run repeated it. The log of the stopped run is the local file `env/sanitizer-run/20261216-051127/synccheck.log`.

These counts cover the launches the 504 tests make on one card. The choice of check and backward by environment variable in a fresh process, and the trace export, rest on the suite without a tool. The other test files of the companion were not part of either run. Both runs cover the kernels of 295a60d. The loop that adds the weighted rows of a group was rewritten after them, and no run covers the new loop. The records of the two runs are [evidence/compute-sanitizer-windows-sm89-20261216.json](evidence/compute-sanitizer-windows-sm89-20261216.json) and [evidence/compute-sanitizer-windows-sm89-20261220.json](evidence/compute-sanitizer-windows-sm89-20261220.json). The output of the tools they summarize is local and not part of this repository.

### What this shows

On this card the single thread check was most of the old route's complete call, and a check spread over the grid removes nearly all of that cost: the new route's forward call stayed under 400 microseconds on every shape, against up to 97.9 milliseconds for the old route. The remaining time of a short call is the host's launches, the four byte copy and its wait. The composition still finishes a step first on Skewed full batch, where one long group's backward runs on one SM. All of it is one card in one machine with one driver, one toolkit and the bounded sizes of the companion, measured beside a working desktop, and it is no general speed claim.

Implementation and verification use AI coding assistance, consistent with [NOTICE](NOTICE).
