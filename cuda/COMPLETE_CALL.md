# A parallel admission check and backward kernel, designed before they are measured

This note fixes the design of two more pieces of the CUDA companion and writes down what I expect a complete call to do once they exist. The first is an admission check that runs on many threads. The second is a backward kernel that uses the mapping of the adaptive forward kernel in [FORWARD_KERNEL.md](FORWARD_KERNEL.md). Everything here was written and committed before any timing run of this work, and the results will sit at the end in a later commit. The single thread check and the one thread per group backward stay in the code and can still be selected, so every comparison can be run again.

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

Peer libraries mostly do not pay this cost. PyTorch's [`SegmentReduce.cu`](https://raw.githubusercontent.com/pytorch/pytorch/main/aten/src/ATen/native/cuda/SegmentReduce.cu) checks lengths with `CUDA_KERNEL_ASSERT` inside its kernels. Its device generic entry in [`SegmentReduce.cpp`](https://raw.githubusercontent.com/pytorch/pytorch/v2.9.1/aten/src/ATen/native/SegmentReduce.cpp) does wait on the host when it is given lengths and `unsafe` is false, with two `.item()` reads of a minimum and a sum check, and its offsets path carries a TODO to add checks. FBGEMM's [jagged softmax backward](https://github.com/pytorch/FBGEMM/blob/main/fbgemm_gpu/src/jagged_tensor_ops/jagged_softmax_backward.cu) and `torch_scatter`'s [`segment_csr`](https://raw.githubusercontent.com/rusty1s/pytorch_scatter/master/csrc/cuda/segment_csr_cuda.cu) do not check their offsets at all. A device assert kills the CUDA context, so a caller cannot catch it and go on, and the existing tests check that a valid call works right after a refused one. So I keep the check, keep the one small copy that carries its answer to Python, and make the part on the device fast. What the copy and its wait cost is measured, not hidden.

## The parallel admission check

`validate_contents_parallel` keeps the meaning of `validate_contents` and spreads the reading over the card.

1. Grid. Blocks of 256 threads, and `min(512, ceil(items / 2048))` blocks, at least one, where `items` is the count the serial kernel reads. That is about 8 items per thread, and a few more where one of the four loops below rounds up on its own. At the bounds the grid has 259 blocks in forward and 267 in backward, where the upstream gradient adds 16384 items, so two or three on each of the 128 SMs. The cap of 512 is never reached inside the bounds. It only limits the grid if the bounds ever grow.
2. Reading. Four loops with a grid stride: thread `t` of the grid takes offset entries `t`, `t + stride` and so on, then values, then logits, then the upstream gradient when there is one. Every loop bound comes from admitted metadata, never from an offset, so no tensor content becomes an address here either.
3. The test for each item. The serial kernel's tests move into two `__device__` functions, one for an offset entry and one for a floating point entry, and both kernels call the same functions. An offset entry `b` is tested against `offsets[b - 1]` exactly as the serial loop tests it. A floating point entry is converted to `double` and tested with `isfinite` and `fabs(x) > 1000.0`, as it is now.
4. Reduction. Each thread ORs the bits of its own items. `__reduce_or_sync` combines the 32 lanes of a warp, which compute capability 8.0 and later provide and this `sm_89` build has. In a grid of one block, the 8 warp codes go through shared memory and thread 0 stores the block's code, so that grid needs no zeroed status. In a larger grid, lane 0 of each warp whose code is not zero does one `atomicOr` into a status the host zeroed with `cudaMemsetAsync` on the same stream before the launch. A valid input therefore does no atomic at all.
5. The host side does not change. The same four byte copy, the same stream synchronization and the same three checks in the same order.

The code the host reads is the same integer as the serial kernel's for every input. Both kernels apply the same tests to the same items, and OR is associative and commutative, so neither the grid nor the order in which blocks finish can change the result. Since the host side is shared, every input the contract refuses raises the same `RuntimeError` with the same message on both paths, including an input with several kinds of fault, where the offset message still comes first.

A one block grid covers up to 2048 items, which includes the empty batch, empty groups and Singletons. Those calls enqueue exactly what the serial path enqueues, with no memset. Larger calls add one memset. I chose that so the smallest calls, where a single extra enqueue is a visible share of about 30 microseconds, do not pay for a speedup they cannot use.

I considered a test on the raw bits in place of the `double` comparison. For float32 and float64 alike, a value fails exactly when its magnitude bits exceed those of 1000.0, so a single integer comparison would give the same answer without any double arithmetic. I keep the shared `double` test because sharing the function makes the two kernels agree by construction. At the bounds it costs about three double operations for each of 528513 items, spread over 128 SMs at 2 per clock each, roughly 2 microseconds.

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
8. JVP and double backward keep their one thread per group kernels in this extension. Only their admission can switch.

## How each path is selected

Two variables join `RAGGED_POOL_CUDA_FORWARD`. Each is read once when the library loads, and an unknown value is refused at the first call that needs it.

1. `RAGGED_POOL_CUDA_ADMISSION`, unset or `serial` for the single thread check and `parallel` for the new one. It applies to every operation that admits contents, `_forward_study` included, and to the tangent check.
2. `RAGGED_POOL_CUDA_BACKWARD`, unset or `existing` for `pool_backward` and `adaptive` for the new kernel. It applies to `_backward`, so to every route that differentiates `pool`.

The defaults stay as they are until the study below has run. Finish line 6 of the charter's extension decides whether they change.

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

Path step 2, the admission check:

1. The whole CUDA suite with no `RAGGED_POOL_CUDA_` variable, and again with `RAGGED_POOL_CUDA_ADMISSION=parallel`. Every existing refusal test runs on the parallel path in the second run.
2. A new test that sends each refusing content input through `_route_forward` and `_route_backward` with both admissions and requires the same error message. It covers every bad offset list and bad value of the existing tests, faults in the first, a middle and the last block of a grid of more than one block, inputs right at 2048 and 2049 items where the grid grows from one block to two, and inputs with two kinds of fault at once.
3. A forward call on the parallel path under `torch.cuda.set_sync_debug_mode("warn")`, which must warn exactly once. In the installed `torch==2.9.1+cu128`, `c10/cuda/CUDAFunctions.h` makes `memcpy_and_sync` warn in that mode, so the one warning is the four byte copy. The mode only sees synchronizations that pass through those functions, so the profiler timeline below is the independent check that no other wait remains.

Path step 3, the backward kernel:

1. The whole CUDA suite with no variable and with `RAGGED_POOL_CUDA_ADMISSION=parallel`, `RAGGED_POOL_CUDA_FORWARD=adaptive` and `RAGGED_POOL_CUDA_BACKWARD=adaptive` together. The existing float64 `gradcheck` runs on both.
2. New tests that compare both gradients of the adaptive backward with float64 autograd of the CPU reference on the fourteen study shapes and on generated batches around every switch, inside the documented tolerances, float32 `rtol=2e-4, atol=2e-6` and float64 `rtol=2e-10, atol=2e-12`. A float64 `gradcheck` with finite differences runs through `_route_backward` on groups on both sides of the switch. Two launches on the same inputs must give identical bytes.

A sanitizer or accuracy finding in either step stops the path and goes to my desk, as the extension says.

## Study protocol

Everything in this section is fixed before the first timing run.

1. Environment. As in the forward study: Windows x64, CPython 3.11.8, `torch==2.9.1+cu128`, CUDA 12.8.1 with NVCC 12.8.93, MSVC 19.44, `sm_89` only, the RTX 4090 in this machine, unlocked clocks. A new script, `examples/complete_call_study.py`, checks the same environment and the same installed wheel the forward study checks.
2. Sharing the machine. The run takes the shared lock and starts only with no game on the card. Under my Decided 43 it times beside the ordinary load of a working desktop and records the card's load with every sample: after each sample's second clock read, outside the timed span, the script reads utilization and memory in use through NVML, which the driver installs, called through `ctypes` because the acceptance environment holds no `pynvml`, and stores them beside the sample. It also keeps the five `nvidia-smi` readings before the start and one reading before and after every case. NVML's utilization is the share of a recent sampling period, not of the sample itself, and the record says so.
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

Finish line 6 lets `adaptive` and the new backward become the default only if the new route is no slower on every row with the suite passing both ways. The rows are the 28 medians of `P` above, the complete forward call and the step on each of the fourteen shapes. No slower can be read two ways, and which one decides is a question for me before the study runs, not after.

1. Exactly. `P` passes a row only when its median is below the median of `O`. On Empty batch and Empty groups both routes do the same work, so that is decided by chance, because host clock medians of equal work land on either side of each other.
2. With the band the predictions use. `P` passes a row unless `O < P` holds, so a median of `P` up to 10 percent above that of `O` still passes.

The record keeps both readings for every row. By the predictions above, `P` passes all 28 rows with the band, and passes the 24 rows of the other twelve shapes exactly, with no prediction for the four rows of the two empty shapes.

My Decided 52 of December 4, given before any timing, chose a third reading that joins the two. On the 24 rows of the twelve shapes that do work, `P` passes a row only when its median is at or below the median of `O`, so a tie passes and anything slower fails. On the four rows of Empty batch and Empty groups, where both routes do the same work, `P` passes when its median is at most 10 percent above the median of `O`, the upper side of the band of `P ≈ O`, and passes whenever it is faster, because a strict comparison of equal work only measures chance. Both compare whole twentieths of a microsecond, as the chains do. The record stores this reading beside the other two for every row, counts the rows it passes, and it alone decides finish line 6.

### Where I expect a miss to come from

1. The admission shares rest on assumption 2, which no record measures. If the launch, the copy and the wait take 10 microseconds and not 16, every share of the new route falls by about a third and several land below their range.
2. The step on One full group, `P < C`, and on Skewed full batch, `C < P`. Both rest on assumption 4 for one long group on one SM. At 3 times the forward kernel One full group moves to `P ≈ C`, and at 2 times Skewed full batch moves to `P ≈ C`.
3. The step on Many short, `O ≈ C`, and on Narrowest full batch, `O < C`, rests on assumptions 1 and 6. A difference of 50 microseconds in the composition's backward moves either one across the band, and so does a serial scan at the second forward run's 40 nanoseconds per item, which adds about 30 microseconds to the old step on Narrowest full batch.
4. Empty batch and Empty groups, `P ≈ O`, can fail by the scatter between rounds that already moved the first forward run's Empty groups by 11 percent.
5. Numbers item 2. Any value of either gradient whose exact result lies near a float32 rounding boundary can round differently, and then the bytes of `grad_values` or `grad_logits` differ there. `grad_logits` is the more likely, because a dot product that nearly cancels has a small result, and the last bits of a `double` matter more to a small result.

## Limits

The study will measure one card in one machine with one driver, one toolkit, the bounded sizes of the companion and the timing method above, beside the ordinary load of a working desktop. It says nothing about other GPUs, other sizes or a general speed advantage, and the companion still claims none. The contract's bounds and errors stay as they are. JVP and double backward keep one thread per group. No existing results file changes and no example route is added. The CPU wheel, the pin and `NOTICE` stay as they are. A Compute Sanitizer run of the new kernels needs the elevated helper and my hands, and it is listed for me with its command once the kernels exist.

Implementation and verification use AI coding assistance, consistent with [NOTICE](NOTICE).
