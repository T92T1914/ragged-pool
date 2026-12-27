# Capturing the call in a CUDA graph

This note describes a route on which one pooling call can be captured in a CUDA graph and replayed. The default route cannot be captured, because it waits on the host for the answer of its admission check before it launches a kernel. The route here leaves that answer on the card, the kernel reads it there, and the caller reads it after the replay. It is opt in. The default route, its errors and its bounds stay as they are.

The cost model and the predictions below were written before anything on this route was timed. A timing run on December 26, 2026 judged them, and 22 of the 48 held, as [Results](#results) describes. The loop of the kernel that adds the weighted rows was rewritten later that day, and the route has not been timed since. The note makes no general speed claim.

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

Since December 27, 2026 each operation of the companion that waits on the host has that tag, which PyTorch calls `cudagraph_unsafe`. `ragged_pool_deferred` has none, because it does not wait. What the mode does with a tagged operation depends on `torch._inductor.config.graph_partition`, which torch 2.9.1 switches on unless `TORCHINDUCTOR_GRAPH_PARTITION=0` is set before its compiler loads. Setting it before `import torch` is early enough.

1. With the setting on, the mode runs the tagged operation outside its captures, captures the rest of the graph and logs that it split the graph. A call of `pool` without gradients returns the bytes of the eager call. A step with gradients still stops with an error. The native `_backward` returns two tensors, a captured part passes them on, and PyTorch then finds that their memory does not belong to its captures.
2. With the setting off, the mode captures nothing of a graph that contains a tagged operation and logs the name of the first one. After it skips a forward graph it does not capture the backward graph either, and logs nothing about that one. The output and the gradients have the bytes of the eager ones. With `ragged_pool_deferred` the forward graph is captured and only the backward graph is not.

The cache that the compiler keeps on disk does not take the tag into account. A graph that was compiled there with an earlier build of the companion fails as before until that cache is cleared. The first prediction above and its result below describe the code before the tag, and a new run of the study script would count that prediction as a miss.

### Where a miss is likely

1. The 15 microseconds of a replay. If it costs 30, `G` still finishes first on the short shapes and the first floor prediction misses.
2. The split of the 16 microseconds that `D` saves, and with it the ties of `D` and `F`.
3. The composition's launches on the card. The trace has them on one shape, and the gaps between them under capture are a guess.
4. Kernels of 5 to 10 microseconds. The event timer moves in steps of about 1.02 microseconds.

## Limits

No Compute Sanitizer run covers the guarded kernel. The study covers one card in one machine with one driver, one toolkit and the bounded sizes of the companion. The time to capture a graph and the memory it holds are not timed. A graph holds its buffers and its output for as long as it lives. A model that holds here says nothing about another card, and nothing in this note is a general speed claim.

## Results

The study ran once, on December 26, 2026 at 07:30 UTC, from `examples/graph_study.py` at revision 033d614. The installed package was built from e821db3, which has the same native code and the same Python package. The record is [evidence/graph-capture-study-windows-sm89-20261226.json](evidence/graph-capture-study-windows-sm89-20261226.json), with 250 samples for every route on every shape it ran on. The predictions were committed in d1786ad, whose message says nothing on the route had been built or timed. The code of the route followed in the next commit. Later commits corrected the wording and, on the two shapes without items, the model's number for `H`. No chain and no bound changed. The second prediction about the floor was reworded in dcc5e4b, whose message says the same, and 2c87ab0 corrected the reason beside it. The outcome depends on that wording, as the list about the floor describes. The trial run came after dcc5e4b and before 4e057f1.

22 of the 48 predictions held: 5 of the 14 chains on the card, 2 of the 14 for the native routes, 12 of the 14 for the composition, 1 of the 3 about the floor and 2 of the 3 about `reduce-overhead`. All 26 misses are named below.

### What the measurement stood on

1. The clock. NVML read 2865 MHz after each of the 21000 complete calls on thirteen shapes and after 197 of the 210 blocks on the card. All other readings are 2520 MHz and belong to Empty batch.
2. The load. The card belonged to a working desktop. Five utilization readings before the start were 16, 3, 3, 3 and 3 percent. The log of the run is not part of the record. It shows exit code 0, no game open and a processor load with a median of 24 percent.
3. The scheduler. Hardware accelerated GPU scheduling was on.
4. The event timer. Its steps are about 1.02 microseconds, as in the earlier studies.
5. The bytes. Every output that was checked passed against float64 math on the CPU, one for each route before the timing and the last of every block. `D`, `G` and `F` returned the bytes of `A` on all fourteen shapes, `B` on the seven it ran on, and `H` returned the bytes of `C`.

### On the card

Microseconds, the median with the 5th and 95th percentiles in brackets, here and in the next tables. On Empty batch `A` launches no kernel, so its event pairs enclose no work.

| Case | `A` | `D` | `G` | Model, `D` and `G` | Predicted | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| Empty batch | 2.0 (1.0 to 13.3) | 4.1 (3.1 to 63.6) | 4.1 (3.1 to 39.0) | 4.3 | `D ≈ G` | held |
| Empty groups | 4.1 (3.1 to 31.8) | 16.4 (5.1 to 41.1) | 5.1 (4.1 to 37.0) | 6.1 | `A < D ≈ G` | missed, `D ≈ G` ratio 3.216 |
| Singletons | 6.1 (5.1 to 30.2) | 16.4 (8.2 to 38.4) | 7.2 (6.9 to 40.5) | 8.0 | `A < D ≈ G` | missed, `D ≈ G` ratio 2.278 |
| Many short | 6.1 (5.1 to 33.8) | 20.5 (10.2 to 44.2) | 16.4 (8.2 to 43.0) | 10.7 | `A < D ≈ G` | missed, `D ≈ G` ratio 1.250 |
| Balanced | 9.2 (8.2 to 35.3) | 24.6 (13.3 to 57.9) | 12.3 (11.3 to 69.5) | 12.9 | `A < D ≈ G` | missed, `D ≈ G` ratio 2.000 |
| Skewed | 89.1 (88.1 to 89.1) | 93.2 (93.2 to 94.2) | 92.2 (91.1 to 93.2) | 93.8 | `A ≈ D ≈ G` | held |
| One long | 133.1 (132.1 to 135.2) | 137.2 (136.2 to 138.2) | 136.2 (135.2 to 137.2) | 138.1 | `A ≈ D ≈ G` | held |
| Wide | 10.2 (10.2 to 38.9) | 16.4 (14.3 to 56.4) | 13.3 (12.3 to 41.5) | 15.2 | `A < D ≈ G` | missed, `D ≈ G` ratio 1.233 |
| Full batch float32 | 9.2 (8.2 to 43.5) | 23.6 (14.3 to 62.3) | 14.9 (13.3 to 61.6) | 16.4 | `A < D ≈ G` | missed, `D ≈ G` ratio 1.584 |
| Full batch float64 | 8.2 (8.2 to 40.9) | 21.5 (13.3 to 43.2) | 12.3 (11.3 to 48.3) | 16.4 | `A < D ≈ G` | missed, `D ≈ G` ratio 1.748 |
| One full group | 286.7 (285.7 to 287.7) | 293.9 (292.9 to 297.5) | 292.9 (291.8 to 471.6) | 294.8 | `A ≈ D ≈ G` | held |
| Narrowest full batch | 6.1 (5.1 to 34.3) | 19.4 (9.2 to 43.3) | 14.3 (8.2 to 49.5) | 10.7 | `A < D ≈ G` | missed, `D ≈ G` ratio 1.357 |
| Skewed full batch | 340.0 (340.0 to 341.5) | 346.1 (346.1 to 348.2) | 345.1 (344.1 to 346.6) | 347.2 | `A ≈ D ≈ G` | held |
| Widest singletons | 5.9 (5.1 to 30.7) | 18.4 (9.2 to 42.2) | 9.2 (8.2 to 72.3) | 9.7 | `A < D ≈ G` | missed, `D ≈ G` ratio 2.000 |

### Complete call

| Case | `A` | `D` | `G` | `F` | Predicted | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| Empty batch | 35.0 (33.8 to 43.1) | 17.1 (15.3 to 22.7) | 8.7 (8.5 to 12.3) | 42.4 (41.2 to 57.1) | `G < D ≈ F < A` | missed, `D ≈ F` ratio 0.403, `F < A` ratio 1.211 |
| Empty groups | 45.5 (42.9 to 55.8) | 21.7 (20.0 to 25.5) | 9.0 (8.8 to 19.0) | 43.0 (41.3 to 64.0) | `G < F < D < A` | missed, `F < D` ratio 1.984, `F < A` ratio 0.946 |
| Singletons | 47.8 (44.1 to 70.8) | 21.9 (19.6 to 39.2) | 11.7 (11.4 to 17.4) | 54.6 (52.3 to 91.9) | `G < D ≈ F < A` | missed, `D ≈ F` ratio 0.401, `F < A` ratio 1.142 |
| Many short | 52.7 (47.6 to 102.4) | 26.1 (23.4 to 43.7) | 16.2 (15.3 to 19.5) | 69.2 (57.7 to 77.0) | `G < D ≈ F < A` | missed, `D ≈ F` ratio 0.377, `F < A` ratio 1.312 |
| Balanced | 53.9 (47.2 to 77.3) | 27.3 (25.5 to 40.0) | 18.7 (17.8 to 23.0) | 61.0 (57.2 to 117.9) | `G < D ≈ F < A` | missed, `D ≈ F` ratio 0.448, `F < A` ratio 1.132 |
| Skewed | 143.0 (128.1 to 173.6) | 109.1 (105.5 to 142.8) | 98.1 (97.6 to 114.9) | 142.4 (137.1 to 191.0) | `G < D ≈ F ≈ A` | missed, `D ≈ F` ratio 0.766, `D ≈ A` ratio 0.763 |
| One long | 174.6 (171.3 to 222.4) | 152.9 (149.4 to 316.4) | 142.1 (140.9 to 161.8) | 188.1 (180.6 to 235.8) | `G < D ≈ F ≈ A` | missed, `G < D` ratio 0.929, `D ≈ F` ratio 0.813, `D ≈ A` ratio 0.876 |
| Wide | 51.8 (49.2 to 72.2) | 29.6 (26.9 to 40.3) | 20.2 (18.6 to 31.7) | 59.9 (57.6 to 173.9) | `G < D < F < A` | missed, `F < A` ratio 1.156 |
| Full batch float32 | 55.7 (48.8 to 79.2) | 27.8 (25.3 to 35.3) | 20.6 (19.0 to 32.9) | 59.4 (58.0 to 78.9) | `G < D < F ≈ A` | held |
| Full batch float64 | 55.5 (47.8 to 74.1) | 26.8 (26.0 to 33.9) | 19.0 (17.4 to 33.5) | 60.1 (57.1 to 81.7) | `G < D < A ≈ F` | held |
| One full group | 337.0 (326.5 to 396.9) | 310.5 (305.8 to 536.4) | 300.1 (297.9 to 441.6) | 350.9 (339.2 to 446.9) | `G ≈ D ≈ A ≈ F` | missed, `G ≈ A` ratio 0.890, `G ≈ F` ratio 0.855, `D ≈ F` ratio 0.885 |
| Narrowest full batch | 55.5 (47.1 to 86.8) | 27.8 (24.8 to 41.5) | 16.5 (15.3 to 22.4) | 70.7 (56.7 to 92.8) | `G < D ≈ F < A` | missed, `D ≈ F` ratio 0.393, `F < A` ratio 1.274 |
| Skewed full batch | 385.4 (379.8 to 502.2) | 360.7 (357.8 to 497.1) | 351.8 (350.4 to 523.4) | 395.6 (390.5 to 575.3) | `G ≈ D ≈ F ≈ A` | missed, `G ≈ F` ratio 0.889 |
| Widest singletons | 55.3 (47.7 to 108.8) | 25.9 (23.5 to 81.8) | 15.7 (14.6 to 32.9) | 70.7 (57.8 to 139.9) | `G < D ≈ F < A` | missed, `D ≈ F` ratio 0.366, `F < A` ratio 1.278 |

`B` ran on the seven shapes a bucket serves with padding, spare groups or both.

| Case | `F` | `B` | `B` minus `F` |
| --- | --- | --- | --- |
| Empty batch | 42.4 (41.2 to 57.1) | 78.1 (76.0 to 103.9) | 35.7 |
| Empty groups | 43.0 (41.3 to 64.0) | 78.5 (76.9 to 124.5) | 35.5 |
| Balanced | 61.0 (57.2 to 117.9) | 97.6 (88.7 to 239.1) | 36.6 |
| Skewed | 142.4 (137.1 to 191.0) | 175.8 (164.8 to 269.3) | 33.4 |
| One long | 188.1 (180.6 to 235.8) | 216.0 (210.1 to 280.2) | 27.9 |
| Wide | 59.9 (57.6 to 173.9) | 97.8 (88.7 to 145.8) | 37.9 |
| One full group | 350.9 (339.2 to 446.9) | 386.6 (371.3 to 563.5) | 35.7 |

### The composition

| Case | `G` | `H` | `C` | Model, `H` | Predicted | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| Empty batch | 8.7 (8.5 to 12.3) | 32.5 (32.3 to 38.6) | 351.8 (332.8 to 553.4) | 111 | `G < H < C` | held |
| Empty groups | 9.0 (8.8 to 19.0) | 32.1 (31.8 to 39.7) | 366.8 (346.6 to 558.3) | 111 | `G < H < C` | held |
| Singletons | 11.7 (11.4 to 17.4) | 60.2 (59.8 to 66.7) | 641.1 (582.3 to 959.6) | 164 | `G < H < C` | held |
| Many short | 16.2 (15.3 to 19.5) | 64.8 (64.5 to 79.1) | 616.5 (585.9 to 953.4) | 164 | `G < H < C` | held |
| Balanced | 18.7 (17.8 to 23.0) | 68.9 (68.4 to 93.4) | 617.9 (586.6 to 946.4) | 164 | `G < H < C` | held |
| Skewed | 98.1 (97.6 to 114.9) | 99.8 (99.3 to 116.4) | 660.7 (605.1 to 996.0) | 178 | `G < H < C` | missed, `G < H` ratio 0.983 |
| One long | 142.1 (140.9 to 161.8) | 271.9 (271.4 to 551.9) | 790.3 (752.3 to 1035.3) | 340 | `G < H < C` | held |
| Wide | 20.2 (18.6 to 31.7) | 81.5 (81.1 to 95.0) | 608.2 (573.2 to 902.9) | 164 | `G < H < C` | held |
| Full batch float32 | 20.6 (19.0 to 32.9) | 78.6 (78.3 to 84.5) | 619.0 (587.5 to 857.8) | 164 | `G < H < C` | held |
| Full batch float64 | 19.0 (17.4 to 33.5) | 94.8 (94.4 to 104.8) | 617.7 (586.9 to 832.5) | 164 | `G < H < C` | held |
| One full group | 300.1 (297.9 to 441.6) | 287.8 (285.9 to 434.1) | 879.5 (784.5 to 1115.8) | 360 | `G < H < C` | missed, `G < H` ratio 1.043 |
| Narrowest full batch | 16.5 (15.3 to 22.4) | 66.3 (65.8 to 82.4) | 649.7 (579.5 to 939.9) | 164 | `G < H < C` | held |
| Skewed full batch | 351.8 (350.4 to 523.4) | 182.2 (181.1 to 281.3) | 720.5 (684.2 to 1033.8) | 277 | `H < G < C` | held |
| Widest singletons | 15.7 (14.6 to 32.9) | 62.3 (61.9 to 76.2) | 641.9 (585.2 to 963.7) | 164 | `G < H < C` | held |

### The misses and their reasons

On the card, nine chains missed, all on `D ≈ G`: Empty groups and the eight shapes with items and no group of 1000 or more. The median of `D` is 1.2 to 3.2 times that of `G` there. The model gave both the same time, and the 5th percentiles of both lie between 0.4 microseconds above it and 5.1 below. The medians of `D` lie 1 to 12 microseconds above the model on all nine. Those of `G` lie above it only on Many short and Narrowest full batch. Many samples hold extra time. On those nine shapes 49 to 80 percent of the samples of `D` lie more than 5 microseconds above its 5th percentile, 31 to 60 percent of those of `G`, and 31 to 48 percent of those of `A`, which times one kernel. Half of these samples lie 10 to 24 microseconds above it. On the four long shapes at most 8 percent of the samples of any route are that far off. The extra time also appears where a pair encloses a single launch, in `A` and in 44 and 46 percent of the samples of `D` and `G` on Empty batch. Its cause is not explained.

In the complete call, twelve chains of the native routes missed. Two numbers of the model account for most of them.

1. `D` costs less than the model gave it. Leaving out the copy and the wait saved 17.9 microseconds on Empty batch, where the model had 10. With the fill of the output as well the saving was 21.7 to 33.9 on the other shapes, where the model had 16. That puts `D` below `A` on Skewed and One long, where a tie was predicted, and within 10 percent of `G` on One long.
2. `F` costs more. It took 33.7 to 55.0 microseconds more than `G`, and the model had 16 to 37. If the read of the status costs `F` what the copy and the wait cost `A`, it took about 18 and not 8. On Empty batch that leaves about 16 for one copy of 8 bytes, two copies of nothing and the Python code around them, where the model had 8.

Together they break `D ≈ F` on every shape where it was predicted except Skewed full batch, and `F < D` on Empty groups. The second one is enough to break `F < A` on seven of the eight shapes where it was predicted. On Empty groups the pair missed because `A` was faster as well, 45.5 microseconds where the model had 55. `F` is below `A` there, by 5 percent. On One full group and Skewed full batch `G` lies more than 10 percent below `F`, and on One full group it lies more than 10 percent below `A` as well. The model's own numbers already had those two pairs of One full group and the pair `D` and `A` on Skewed past 10 percent, as the section Predictions says.

The composition missed `G < H` on two shapes. On Skewed the two medians are 98.1 and 99.8 microseconds. On One full group `H` finished first, 287.8 against 300.1. The model had `H` too high on every shape, by 68 to 103 microseconds. It assumed gaps of 1.35 microseconds between the launches of a graph. In [the trace of `G`](evidence/graph_study-033d614-20261226-012945-trace-G.json) the pooling kernel starts 0.19 microseconds after the check has ended. The gap after the memset was longer, 5.1 to 10.3 microseconds in the three calls. If the 53 gaps of the composition were all 0.19, they would take 10.1 microseconds, where the model had 71.6. That is 61.5 less, and the misses on the shapes with items are 68 to 103. On five of those shapes the whole call took 60 to 69 microseconds. The model had 77 for the launches alone, so that number was too high there. No trace of `H` was taken, so the length of its own gaps is not known.

The floor:

1. The host's part of `G` lies between 5.5 and 8.8 microseconds on the twelve shapes with items, below the predicted 10 to 20. The note called the 15 behind that range the weakest number of the model.
2. The second prediction held as it stood at the run. `A` took 31.6 to 44.9 microseconds more than `G`. Its first wording, in d1786ad, compared only the host's parts of the two. Without the estimated 4 microseconds that `A` spends on the card for its output and its copy, the difference is about 28 to 41, and Wide, One long and Skewed full batch fall below the predicted 30. By that wording it missed.
3. `B` took 27.9 to 37.9 microseconds more than `F`, and only One long is inside the predicted 5 to 30. The model assumed 15 for six slices and one addition. Which of them took longer is not explained.

`torch.compile` with `mode="reduce-overhead"` did what the trial run had shown. The recording of `pool` failed with the CUDA error about the wait, `ragged_pool_deferred` was captured without a skip, and the composition stopped with the `OverflowError` of the static launcher, which is the miss. With that launcher switched off the mode recorded two graphs without a skip, and the outputs matched the eager ones.

### The model against the measurement

Complete call, the measured median minus the model, in microseconds.

| Case | `A` | `D` | `G` | `F` | `H` |
| --- | --- | --- | --- | --- | --- |
| Empty batch | -6.5 | -14.4 | -7.8 | +9.9 | -78.3 |
| Empty groups | -9.5 | -17.3 | -9.2 | +8.8 | -78.7 |
| Singletons | -12.3 | -22.2 | -8.5 | +8.4 | -103.4 |
| Many short | -8.4 | -19.0 | -6.7 | +20.2 | -98.8 |
| Balanced | -9.3 | -19.9 | -6.4 | +9.5 | -94.7 |
| Skewed | -1.1 | -19.0 | -7.9 | +10.0 | -77.9 |
| One long | -13.5 | -19.2 | -8.2 | +10.4 | -68.1 |
| Wide | -13.4 | -19.6 | -7.2 | +5.2 | -82.1 |
| Full batch float32 | -8.5 | -20.4 | -7.9 | -0.4 | -85.0 |
| Full batch float64 | -7.7 | -20.4 | -9.6 | -5.0 | -68.8 |
| One full group | -4.7 | -15.2 | -6.9 | +7.2 | -71.9 |
| Narrowest full batch | -5.6 | -17.4 | -6.4 | +21.7 | -97.3 |
| Skewed full batch | -9.6 | -18.3 | -7.6 | +5.0 | -94.6 |
| Widest singletons | -4.8 | -18.2 | -6.2 | +22.6 | -101.3 |

`A`, `D`, `G` and `H` were faster than the model on every shape, and `F` was slower on all but Full batch float32 and Full batch float64. `A` took 1 to 14 microseconds less than the model. Against its own medians of December 24 it took 3 to 14 less on eleven shapes, and 38 to 42 less on the three whose host was slower that day. What else changed on the host between the two days is not known.

### Timelines

Three calls of `A`, `D` and `G` on Full batch float32 were profiled after the timing. In the last call of each, the card was busy for 12.9, 10.6 and 10.6 microseconds, inside spans of 58.3, 23.6 and 15.8. `A` launches a memset and three kernels and copies the code to the host after the first kernel. Its second kernel, the fill of the output, starts 24 microseconds after that copy has ended. `D` launches a memset and two kernels. `G` submits all of its work with one `cudaGraphLaunch`, which took 14.1 microseconds under the profiler. The complete call without the profiler took 20.6. The traces are under `evidence`, one for each of [`A`](evidence/graph_study-033d614-20261226-012945-trace-A.json), [`D`](evidence/graph_study-033d614-20261226-012945-trace-D.json) and [`G`](evidence/graph_study-033d614-20261226-012945-trace-G.json). The hashes in the record are those of the files with Windows line endings.

### What this shows

On this card and this machine most of the fixed cost of a default call belongs to the host. On Empty groups the call takes 45.5 microseconds and its replay 9.0, with the same check on the card.

The replay alone cannot stand in for the call. It needs a batch that is already in the static buffers, and it leaves its status unread. With the copies and the read, `F` took longer than the default route on twelve of the fourteen shapes, by 3 to 31 percent. On Empty groups it took 5 percent less, and on Skewed the two are within 1 percent. `F` had a graph of each shape's own size. With a bucket, which serves batches of changing size, the call took longer than the default route on all seven shapes it ran on, by 15 to 123 percent. A capture can save time where the caller writes the inputs into the static buffers, or captures the work around the pooling call too, and reads the status only now and then. The study timed neither use.

The replay of the composition took 9 to 34 percent of the time of the eager one, on inputs already in its buffers and with the result of its check left unread. It replays checked batches only.

Implementation and verification use AI coding assistance, consistent with [NOTICE](NOTICE).
