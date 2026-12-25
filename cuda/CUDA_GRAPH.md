# Capturing the call in a CUDA graph

This note describes a route on which one pooling call can be captured in a CUDA graph and replayed. The default route cannot be captured, because it waits on the host for the answer of its admission check before it launches a kernel. The route here leaves that answer on the card, the kernel reads it there, and the caller reads it after the replay. It is opt in. The default route, its errors and its bounds stay as they are.

The cost model and the predictions below were written before anything on this route was timed. The note makes no general speed claim.

## What capture asks of a call

A CUDA graph is a recorded list of launches with their arguments. [`torch.cuda.graph`](https://docs.pytorch.org/docs/2.9/notes/cuda.html#cuda-graphs) records what a stream is given and runs none of it, and a replay submits the whole list in one call from the host. The PyTorch 2.9 documentation names what that rules out:

1. The captured region must not wait on the host.
2. Work on the CPU is left out of a replay.
3. A replay uses the same memory addresses every time.
4. Shapes and control flow are fixed at capture.

The default route breaks the first rule. Its check writes a four byte code on the card, and `memcpy_and_sync` brings the code to the host, where a refused batch raises an error. No kernel that uses an offset as an index is launched before the code is known to be 0. That order is what keeps a bad offset from being used as an address, so a route without the wait has to keep it by other means.

## The route

`ragged_pool_cuda::pool_deferred` takes the three inputs of `pool` and returns two tensors, the pooled rows and `status`, one int32 entry. [src/ragged_pool_cuda/deferred.py](src/ragged_pool_cuda/deferred.py) wraps it as `ragged_pool_deferred`. It does three things on the current stream.

1. It checks the metadata on the host and raises the same errors as `pool` for it. Shapes, dtypes and bounds are known without reading the card.
2. It launches the parallel check from [COMPLETE_CALL.md](COMPLETE_CALL.md) with `status` as its target.
3. It launches `pool_forward_adaptive_guarded`, which reads `status` first. When the code is 0 it runs the same two group functions as the adaptive kernel of [FORWARD_KERNEL.md](FORWARD_KERNEL.md). When it is not 0, no block reads an offset and every entry of the output becomes NaN.

Both kernels run on one stream, so the second starts after the first has written its code. That gives the order of the default route without the host.

The default route allocates its output filled with zeros, and the adaptive kernel leaves the row of an empty group alone. The guarded kernel writes those zeros itself. A replay writes into the same memory as the one before it, so a kernel that skipped a row would leave the old row there. It also saves the launch of the fill.

`raise_for_status(status)` copies the four bytes to the host, waits, and calls the same C++ function that raises the refusals of the default route, so the error class and the text are the same. Between a capture and its first replay the entry holds whatever the memory held, and `raise_for_status` refuses a value outside the four bits of the check. That finds some of those values and not all of them, so a status means nothing before a replay.

### What the caller has to know

1. Until `raise_for_status` returns, the pooled rows of a refused batch are NaN and nothing has said so.
2. Each replay writes `status` again. A caller who reads it only now and then collects the codes inside the captured region, with `seen.bitwise_or_(status)` on an entry of their own, and gives `seen` to `raise_for_status`.
3. The status is read on the stream the pooling ran on, or on the stream current at the replay.
4. Only the forward pass is free of waits. The gradient comes from the native `_backward`, which checks its inputs again and waits, so a refused batch gives no gradient even when its status was never read. JVP and double backward wait as before.

`RAGGED_POOL_CUDA_ADMISSION=deferred`, set before the library loads, makes the public `pool` run this route and read the status at the end of the call. `pool` then still waits once, raises its errors at the call and cannot be captured. The setting exists so that the whole test suite can run on the guarded kernel. With another forward kernel selected it means the same as `parallel`.

## Static shapes

`N` and `B` change from batch to batch, and a graph has one shape. `CapturedPool` in [src/ragged_pool_cuda/captured.py](src/ragged_pool_cuda/captured.py) holds buffers for a fixed number of items and groups, copies a batch into them and pads the rest. It stays inside the contract of `pool`, so the kernels do not know about padding.

1. The values and logits past the batch are zeros.
2. The groups past the batch take the padding items, spread evenly, because one group holding all of them would run on one SM and take the time of a long group.
3. The offsets of the padding are computed on the card from the last offset of the batch. They end at the capacity only when the batch's own offsets end at its `N`. A fixed tail would hide a batch whose offsets stop short.

The buckets are 128 groups with 256, 1024 or 4096 items, for one width and one dtype. `bucket_items` names the smallest that fits. Padding items need a group of their own, so a batch of exactly 128 groups fits only when its `N` equals the capacity. A caller with such batches makes a `CapturedPool` of that exact size.

The class serves the forward pass and refuses inputs that need a gradient while gradients are on. Its result is a view of memory the next call writes again. It copies its inputs, so it also takes values that are not contiguous and negative views, which `pool` refuses.

## The cost model

A complete call on this card is mostly host time. [The Triton study](TRITON_KERNEL.md#results) measured the default route at 55.1 microseconds on Empty groups, where the kernel took 3.2. A capture replaces the launches of a call with one submission, so it separates the part of that floor that belongs to the host from the part that belongs to the card. No earlier record does.

The model gives the time on the card, in microseconds:

```text
card  = memset + check + pool
memset = 0.35 + 1.35                      when the check's grid has more than one block
check  = 1.5 + c * items / 528513         c is 2.6 for float32 and 3.6 for float64
pool   = 1.35 + (kernel - 2.8)            when the batch has a group
```

`items` counts the entries the check reads, `(B + 1) + N * D + N`, and 528513 is that number at the bounds. `kernel` is the median of the adaptive kernel in [the December 24 record](evidence/triton-kernel-study-windows-sm89-20261224.json).

1. [The trace of the complete call study](evidence/complete_call_study-f008078-trace-P.json) shows Full batch float32 on the card. In its two warm forward calls the memset took 0.35, the check 3.7 and 3.8, the fill of the output 0.8 and the pooling kernel 6.3 and 6.5. The first call of the trace took 5.3 for the check, and the model's 4.1 lies between.
2. The gap of 1.35 is the usual one between two launches the host had already queued. The trace has such gaps only in its first step, from 0.99 to 1.54 microseconds.
3. A pair of CUDA events around that pooling kernel reads 9.2 microseconds and the profiler gives the kernel 6.4. The 2.8 between them are subtracted from every recorded median, and a pair around a whole call gets them back.
4. The constant 1.5 of the check and the 3.6 for float64 are assumed.

The complete call adds the host. Five numbers do it.

1. The default route `A` takes 55 microseconds plus its kernel on the shapes with items, 55 on Empty groups and 41.5 on Empty batch, which launches no kernel. All three come from the December 24 record, where the part beyond the kernel had medians of 52 to 60 on ten shapes. On the last three shapes of that run the host was slower and the part was 87 to 88. The model gives those shapes the same 55.
2. The eager deferred call `D` saves 16 of them, 10 for the copy and the wait and 6 for the launch of the fill. On Empty batch it saves the 10. The split is assumed.
3. A replay `G` costs 15 beyond the time on the card. This is the weakest number of the model. NVIDIA gives about 2.5 microseconds of CPU time for a repeated launch of a straight line graph [on an RTX 3060 under Ubuntu](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements). That page has no figure for Windows, where NVIDIA wrote in 2021 that [submitting work is a call to the operating system](https://developer.nvidia.com/blog/leveling-up-cuda-performance-on-wsl2-with-new-enhancements) under hardware accelerated GPU scheduling too. Both pages were read on December 25, 2026. The clock also covers one `torch.cuda.synchronize` after the call.
4. The whole captured call `F` copies the three inputs into the static buffers, replays, and reads the status. A copy costs 6, or 1 when it has no bytes, and the read costs 8. The bytes of the batch count twice, once read and once written, at 0.8 terabytes per second. These four numbers are assumed.
5. The eager composition `C` keeps its medians from December 24. For the three shapes with the slower host they come from [the December 15 record](evidence/complete-call-study-windows-sm89-20261215.json) instead.

The captured composition `H` costs the same 15 plus its kernels. [The trace of the composition](evidence/complete_call_study-f008078-trace-C.json) shows 54 launches in one forward call on Full batch float32 that ran for 77 microseconds in the first step. With 53 gaps of 1.35 that makes 149 on every shape with items. The two shapes without items take a shorter branch. The model gives it 35 launches of the same mean duration, which makes 96, and the 35 is an estimate. The four shapes with a group of 1000 items or more add what their eager median has above the usual one of its record, 617 on December 24 and 641 on December 15.

## Study protocol

Everything in this section is fixed before the first timing run. [examples/graph_study.py](examples/graph_study.py) runs it.

1. The environment, the machine, the seed, the draws, the fourteen shapes, the repeats and the rule for sharing the machine are those of the study in [TRITON_KERNEL.md](TRITON_KERNEL.md#study-protocol). The record adds the Windows setting for hardware accelerated GPU scheduling, which decides how the driver submits work. It is on for this machine.
2. Routes. `A` is the default route, the parallel check with its wait and the adaptive kernel. `D` is `ragged_pool_deferred` called eagerly, with its status left on the card. `G` is the replay of `D` alone, on inputs that are already in the static buffers. `F` is the call of a `CapturedPool` of the shape's own size followed by `raise_for_status`, which gives what `A` gives. `C` is the eager composition of the forward study with its `.item()` check, and `H` the replay of the same composition with the result of its check left on the card. Nothing in `H` stops a bad offset from being used as an index, so it replays checked batches only. `B` is `F` with the smallest bucket in place of the shape's own size.
3. Correctness comes first. Every output is compared with float64 math on the CPU inside the documented tolerance before any timing, and the outputs of `D`, `G`, `F` and `B` are compared with that of `A` byte for byte. A failed comparison stops the run.
4. Complete call, all routes: synchronize, read `time.perf_counter_ns`, one call in inference mode, synchronize, read the clock.
5. On the card only, `A`, `D` and `G`: a pair of CUDA events behind work that holds the stream until the host has enqueued the whole block. The pair of `A` stands around its kernel, as in the earlier studies. The pairs of `D` and `G` stand around the whole call, the check included, because a graph cannot be opened to time one kernel.
6. A profiler timeline of `A`, `D` and `G` on Full batch float32 is taken after all timing.
7. Output. A new JSON file under `evidence` with its own schema. No existing evidence file changes.

## Predictions

The notation and the rule are those of [FORWARD_KERNEL.md](FORWARD_KERNEL.md#predictions). `A < D` means the median of `A` is more than 10 percent below the median of `D`, and `A ≈ D` means the two are within 10 percent of the smaller one. A chain holds when every pair it implies holds. The chains come from the model's unrounded numbers, and `python examples/graph_study.py --model` prints the table again. The complete call is judged in two chains, the four native routes and the three that show what capture does for a composition. That makes 42 chains.

| Case | Record, `A` | Model, `D` and `G` | On the card | Model of the call, `A / D / G / F` | Native routes | Model, `H / C` | Composition |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Empty batch |  | 4.3 | `D ≈ G` | 42 / 32 / 17 / 33 | `G < D ≈ F < A` | 111 / 347 | `G < H < C` |
| Empty groups | 3.2 | 6.1 | `A < D ≈ G` | 55 / 39 / 18 / 34 | `G < F < D < A` | 111 / 351 | `G < H < C` |
| Singletons | 5.1 | 8.0 | `A < D ≈ G` | 60 / 44 / 20 / 46 | `G < D ≈ F < A` | 164 / 616 | `G < H < C` |
| Many short | 6.1 | 10.7 | `A < D ≈ G` | 61 / 45 / 23 / 49 | `G < D ≈ F < A` | 164 / 585 | `G < H < C` |
| Balanced | 8.2 | 12.9 | `A < D ≈ G` | 63 / 47 / 25 / 51 | `G < D ≈ F < A` | 164 / 571 | `G < H < C` |
| Skewed | 89.1 | 93.8 | `A ≈ D ≈ G` | 144 / 128 / 106 / 132 | `G < D ≈ F ≈ A` | 178 / 631 | `G < H < C` |
| One long | 133.1 | 138.1 | `A ≈ D ≈ G` | 188 / 172 / 150 / 178 | `G < D ≈ F ≈ A` | 340 / 793 | `G < H < C` |
| Wide | 10.2 | 15.2 | `A < D ≈ G` | 65 / 49 / 27 / 55 | `G < D < F < A` | 164 / 644 | `G < H < C` |
| Full batch float32 | 9.2 | 16.4 | `A < D ≈ G` | 64 / 48 / 29 / 60 | `G < D < F ≈ A` | 164 / 618 | `G < H < C` |
| Full batch float64 | 8.2 | 16.4 | `A < D ≈ G` | 63 / 47 / 29 / 65 | `G < D < A ≈ F` | 164 / 620 | `G < H < C` |
| One full group | 286.7 | 294.8 | `A ≈ D ≈ G` | 342 / 326 / 307 / 344 | `G ≈ D ≈ A ≈ F` | 360 / 813 | `G < H < C` |
| Narrowest full batch | 6.1 | 10.7 | `A < D ≈ G` | 61 / 45 / 23 / 49 | `G < D ≈ F < A` | 164 / 708 | `G < H < C` |
| Skewed full batch | 340.0 | 347.2 | `A ≈ D ≈ G` | 395 / 379 / 359 / 391 | `G ≈ D ≈ F ≈ A` | 277 / 754 | `H < G < C` |
| Widest singletons | 5.1 | 9.7 | `A < D ≈ G` | 60 / 44 / 22 / 48 | `G < D ≈ F < A` | 164 / 629 | `G < H < C` |

All times are microseconds. Each chain links neighbours, and no chain can say that two routes tie with a third and not with each other. That happens in three pairs: `D` and `A` on Skewed, and `G` with `A` and with `F` on One full group. The model has them 11 to 13 percent apart and the chain says `≈`, so those two chains would miss if the measurement equalled the model.

1. On the card, `D` and `G` run the same launches, so they tie on every shape. `A` is ahead wherever the kernel is short, because its pair leaves the check out. On the four shapes with a group of 1000 items or more the kernel is so long that the check disappears in it.
2. In the complete call the replay finishes first on every shape but one full group and the skewed full batch, where the kernel is most of the call for every native route.
3. The whole captured call `F` saves the wait inside the call and the separate launches, and pays for three copies and one read. The model has it ahead of `A` on small batches and level with it at the bounds.
4. The captured composition beats the eager one on every shape. The native replay stays ahead of it except on Skewed full batch, where the composition spreads the long group over the whole card and the native kernel keeps it on one SM.

Three more predictions concern the floor.

1. On the twelve shapes with items, the median of `G` in the complete call minus `card`, the model's time on the card without the 2.8 of an event pair, lies between 10 and 20 microseconds. That is the host's part of the floor under capture.
2. On the same shapes the median of `A` in the complete call is at least 30 microseconds above that of `G`. Both run the same check and the same pooling work on the card. `A` also fills its output and copies four bytes there, about 4 microseconds with the gaps, and the rest of the difference is the host's.
3. On the seven shapes a bucket serves with padding, spare groups or both, `B` takes 5 to 30 microseconds more than `F`. It cuts six more slices, out of its buffers, its output and the batch's offsets, and launches one addition for the offsets of the padding, for which the model has no record and assumes about 15. The seven are Empty batch, Empty groups, Balanced, Skewed, One long, Wide and One full group. The four full batches fill a bucket exactly, and the other three have 128 groups and too few items for one.

### `torch.compile` with `mode="reduce-overhead"`

This mode wraps the compiled function in PyTorch's own graph capture, which it calls [CUDAGraph Trees](https://docs.pytorch.org/docs/2.9/torch.compiler_cudagraph_trees.html). It splits a function around an operation it knows it cannot capture, or skips the function, and logs the reason when it skips. A custom operation can carry a tag that says so, and none of the companion's does. Three outcomes are predicted from reading the installed torch 2.9.1, and nothing was run.

1. The default `pool` is one opaque operation without that tag. The mode does not skip it, tries to record it, and the recording fails with a CUDA error about the wait.
2. `ragged_pool_deferred` is captured without a skip.
3. The composition breaks into two graphs at its `.item()`, and both are captured.

A trial run of the script on December 25, 2026, with ten samples per route and shape, whose times are not part of the study, showed the first two as predicted and the third as a miss. By default PyTorch 2.9.1 hands the launch of a compiled kernel to its static launcher, which turns the handle of the stream into a C `long`. On Windows a `long` has 32 bits. The default stream has the handle 0, which fits. This mode runs on a stream of its own whose handle needed 41 bits, so the first launch stopped with an `OverflowError`. The two native calls never reach that launcher, because they hold no compiled kernel. The prediction stays as it was committed and counts as a miss. The study records one more outcome that has no prediction, the composition with `TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0`, which launches through Triton. In a trial of that setting the mode recorded two graphs without a skip.

### Where a miss is likely

1. The 15 microseconds of a replay. If it costs 30, `G` still finishes first on the short shapes and the first floor prediction misses.
2. The split of the 16 microseconds that `D` saves, and with it the ties of `D` and `F`.
3. The composition's launches on the card. The trace has them on one shape, and the gaps between them under capture are a guess.
4. Kernels of 5 to 10 microseconds. The event timer moves in steps of about 1.02 microseconds.

## Limits

No Compute Sanitizer run covers the guarded kernel. The study covers one card in one machine with one driver, one toolkit and the bounded sizes of the companion. The time to capture a graph and the memory it holds are not timed. A graph holds its buffers and its output for as long as it lives. A model that holds here says nothing about another card, and nothing in this note is a general speed claim.

Implementation and verification use AI coding assistance, consistent with [NOTICE](NOTICE).
