# A parallel forward kernel, designed before it is measured

This note fixes the design of a second CUDA forward kernel for the companion and writes down what it is expected to do before any timing run. The design and the predictions above [Results](#results) were written before any measurement. The results sit at the end, in a later commit than the predictions. The text of every prediction is unchanged since it was committed. Later commits changed other wording and updated the statements about the default kernel and the Compute Sanitizer runs. The loop that adds the weighted rows was rewritten on December 26, 2026, after every timing run of this note, and [the build record](evidence/adaptive-kernel-builds-windows-sm89-20261226.json) has times of the kernel before and after that change. The existing kernel stays in the code and can still be selected, so every comparison here can be run again.

## Why the existing kernel is slow by construction

`pool_forward` in [csrc/pool.cu](csrc/pool.cu) launches one block per group with one thread in it. That thread finds the maximum logit, sums the exponentials, then computes every weight a second time and adds weight times value into a 128 entry `double` array, one item and one column at a time. Nothing inside a group runs in parallel. A batch holds at most 128 groups, so the whole GPU never has more than 128 working threads, and each of them is one lane of a 32 lane warp.

Double precision makes that worse on this card. The [CUDA programming guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) lists a 64 to 1 ratio between FP32 and FP64 throughput for compute capability 8.9. This note assumes that a warp instruction in double precision costs about the same issue time with one active lane as with 32, so the existing kernel pays the full price of each double operation for one lane of work.

## The new kernel

`pool_forward_adaptive` keeps the grid of the existing kernel: one block per group, so `B` blocks, and every group stays on one SM. Each block has 256 threads, which is 8 warps. The block reads the length `L` of its own group and picks a mapping.

1. `L == 0`: the block returns. The host already allocated a zero filled output, as it does today.
2. `L <= 32`: warp 0 handles the group alone and the other 7 warps return at once. This is the warp path.
3. `L > 32`: all 8 warps handle the group together. This is the block path.

Both paths loop over items with a stride, so either one can take any length when a study run forces it. A lane or thread with no item of its own starts from negative infinity for the maximum and from 0 for a sum, so idle lanes change nothing.

### Warp path

1. Maximum. Lane `j` reads items `j`, `j + 32` and so on, converts each logit to `double` and keeps its own maximum. A butterfly reduction then leaves the group maximum in every lane: five rounds of `__shfl_xor_sync` in which each lane combines its value with a partner's.
2. Weights. Each lane computes `exp(l - m)` in `double` for its items, keeps them in a shared memory buffer and adds them up. A second butterfly gives every lane the sum `s`. Each lane then replaces its own entries with `exp(l - m) / s`, and `__syncwarp()` makes the weights visible to the whole warp.
3. Accumulation. Lanes map to columns so that consecutive lanes read consecutive values of one row. A row gets `R` lanes, the smallest power of two that is at least `min(D, 32)`, and the warp runs `32 / R` item slots side by side. A lane keeps up to four `double` partial sums, for columns `d`, `d + R`, `d + 2R` and `d + 3R`, over the items of its slot. A butterfly across slots combines the partial sums, and the lanes of slot 0 write the row, cast once to the input dtype.

With `L <= 32` every lane holds at most one item in the first two phases, so those phases have no serial loop at all.

### Block path

1. Maximum. Thread `t` reads items `t`, `t + 256` and so on. Each warp reduces with a butterfly, the 8 warp results go to shared memory, and after a barrier every thread takes the maximum of the 8 in warp order.
2. Weights. A barrier first makes sure every thread has read the 8 maxima before those slots are written again. Each thread then stores `exp(l - m)` for its items in the shared buffer and sums them. The sum goes through the same warp butterfly, shared memory slots and barrier, and the 8 warp sums are added in warp order. Each thread then divides its own entries by `s`, followed by a barrier.
3. Accumulation. The column mapping is the same as on the warp path, with the item slots spread over all 8 warps. Each warp combines its slots with a butterfly and writes its `D` partial sums to shared memory. After a barrier, thread `d` for each `d < D` adds the 8 warp partials in warp order and writes column `d`.

Shared memory per block holds the weights for `min(N, 4096)` items, 8 rows of `D` partial sums and 8 slots for warp results, all `double`. At the bounds that is 4096 plus 1024 plus 8 values, or 41024 bytes, which fits under the 48 KiB a launch may request without opting in to more.

## Why a warp, a block and a switch at 32

The mapping follows two papers on segmented reduction.

Larsen and Henriksen, [Strategies for regular segmented reductions on GPU](https://doi.org/10.1145/3122948.3122952) (FHPC 2017), define three strategies and pick one at run time. Their rule uses one thread per segment only when there are more than 2^16 segments. Otherwise a segment longer than half the workgroup goes to one or more whole workgroups, and shorter segments are packed several to a workgroup. They evaluate four microbenchmarks and two Rodinia applications on an NVIDIA K40. One of the microbenchmarks, Black-Scholes option pricing, is bound by computation rather than memory, and they report the same performance pattern for it as for the others. They also say the best choice depends on the hardware and on the operator.

Cordeiro and Zola, [Optimized Parallel Reduction for Regular and Irregular Segments on GPU](https://doi.org/10.1002/cpe.70715) (Concurrency and Computation: Practice and Experience, 2026), give a segment to a thread, a warp, a block, several blocks or a whole kernel, and choose by the average segment size at run time with thresholds tuned for each GPU. Their warp strategy combines the lanes' partial results with shuffles, as the new kernel does. On an RTX A4500, for the maximum of 32 bit unsigned integers, they measured the warp strategy best from 63 to 254 elements and one block per segment best from 255 to 8105.

This operator never has more than 128 groups, which is far below 2^16, so Larsen and Henriksen's rule would never choose one thread per group here. The existing kernel sits in the regime their rule keeps for very many segments. Both papers give short segments to a warp or to a shared workgroup and long segments to one or more blocks, and that is the shape of the new kernel.

The new kernel departs from them in three places.

1. It chooses per group, not per launch. A batch here can mix lengths, and the Skewed shape below holds 14 singletons beside one group of 1000. A rule on the average length would send all of them down one path.
2. It never packs several groups into one block. With at most 128 groups and the 128 SMs of this card, one group per block lets the block scheduler give each group its own SM, and with it that SM's FP64 units.
3. It never splits one group across several blocks. That keeps the kernel to a single launch with no second reduction pass, and it keeps the order of each group's arithmetic fixed. The cost is plain: a batch with one long group runs that group on one SM while the rest of the card waits.

Larsen and Henriksen's rule with 256 thread blocks would switch at 128, and Cordeiro and Zola measured 255 on their card. Both thresholds were set with a fixed and large total amount of work spread over the whole GPU, so a segment's cost was its share of the card's throughput. Here the batch never holds more than 4096 items and each group has an SM to itself, so a group's cost is the length of its own critical path on one SM. Heavy work per item is not by itself a reason to move the switch, since Larsen and Henriksen saw the same pattern for a compute bound operator. The regime is the reason. A lone warp has the shortest critical path while no lane has to loop, and the block path's barriers start to pay once a lane of a lone warp would walk several items or rows. At 32 the warp path still gives every lane at most one item in the maximum and weight phases, so the switch sits there. My estimate is that the two paths stay within 10 percent of each other from about 16 to 32 items at every width, and up to 64 for narrow rows, so the exact switch should cost little. The sweep below tests that directly.

## What carries over and what changes

1. Admission is unchanged. The metadata checks, the single thread validation kernel, the four byte status transfer and the stream synchronization run before the new kernel exactly as they run before the old one.
2. Each group subtracts its maximum logit first. The maximum is exact in any order, so both kernels subtract the same value, the largest exponential is exactly 1 and the sum is at least 1. Logits in `[-1000,1000]` keep every exponent in `[-2000,0]`, so nothing overflows.
3. Every exponential, sum, weight and product stays in `double`, with one cast to the input dtype at the end. The build keeps the companion's flags, including `--fmad=false`, so a multiply followed by an add stays two rounded operations.
4. The order of the sums changes. The existing thread adds items in index order. The new kernel adds in index order inside a lane, then combines lanes and warps in a fixed tree. The two kernels can differ in the last bits of a `double` sum. After the cast to float32 I expect nearly every output to match the existing kernel exactly and the rest to differ by one unit in the last place. In float64 I expect differences of a few units in the last place for short groups, growing with the length of the group because the existing thread's rounding error grows along its long serial sum. Both stay inside the documented tolerances, float32 `rtol=2e-4, atol=2e-6` and float64 `rtol=2e-10, atol=2e-12`, apart from cancellation near magnitude 1000, where the existing tests already state their own absolute tolerance.
5. The kernel uses no atomics and every reduction tree is fixed, so the same inputs give the same bytes on every run.
6. Backward, JVP and double backward keep their one thread per group kernels.

## How it is selected

The public `pool` operation kept the existing kernel by default until the complete call study in [COMPLETE_CALL.md](COMPLETE_CALL.md), and setting `RAGGED_POOL_CUDA_FORWARD=adaptive` before the library loads switched `pool` to the new kernel for the whole process. Since that study the new kernel is the default and `RAGGED_POOL_CUDA_FORWARD=existing` switches back. Every route that calls `pool`, padded, functional, forward AD, second order, compiled and export included, then goes through the new kernel, so the existing suite runs against it unchanged.

The study and the new tests use one private operation:

```text
ragged_pool_cuda::_forward_study(Tensor values, Tensor logits, Tensor offsets,
                                 int kernel, int switch_length, int repeats) -> (Tensor, Tensor)
```

`kernel` is 0 for the existing kernel and 1 for the new one. Groups with `L <= switch_length` take the warp path. The study's `N` uses 32, and so did the public `pool` until [A switch that follows the width](#a-switch-that-follows-the-width) gave it a switch that depends on `D`. 0 sends every nonempty group down the block path and 4096 sends every nonempty group down the warp path. The operation runs the same admission as `pool`. Since the complete call study that admission is the parallel check unless `RAGGED_POOL_CUDA_ADMISSION=serial` is set, and every run in this note used the single thread check. With `repeats` at 0 it launches the chosen kernel once and returns an empty timing tensor. Otherwise it launches the kernel `repeats` times with a pair of CUDA events around each launch and returns the output with a CPU float64 tensor. That tensor holds the milliseconds of each launch, then one last entry for the span from the first start to the last stop. It has no autograd formula and no fake rule, because it exists for the study and the tests only.

Whether the new kernel becomes the default for `pool` is a decision for after the study and after a Compute Sanitizer run of the new binary, which on this Windows machine needs the elevated helper the [README](README.md) describes. Until then the README's sentence about one thread per group stays true of the default. The study and the runs in [Compute Sanitizer](#compute-sanitizer) below both happened. The complete call study then made the new kernel the default, with a rule for narrow rows that the two December runs in that section cover.

## Study protocol

Everything in this section is fixed before the first timing run.

1. Environment. The companion's tested envelope: Windows x64, CPython 3.11.8, `torch==2.9.1+cu128`, CUDA 12.8.1 toolkit components with NVCC 12.8.93, MSVC 19.44, `sm_89` only and the build flags in [setup.py](setup.py). The device is the RTX 4090 in this machine. The record keeps the driver, the SM count the device reports and the `nvidia-smi` clocks and utilization before and after each run. Clocks are not locked, because that needs administrator rights.
2. Sharing the machine. The run first marks the machine as busy in a lock file, which the other heavy jobs on it check by agreement before they start, and it starts only when `nvidia-smi` shows no other work on the card.
3. Data. Seed 72001 with the generator, the draw order and the clamp to `[-6,6]` of the CPU study's `make_cases` in [examples/cpu_cost.py](../examples/cpu_cost.py). The eight CPU study shapes are drawn first and in that study's order, so they get the same values and logits it used, and the upstream tensors it also draws go unused here. The six bound shapes and then the sweep follow from the same generator. Everything is drawn on the CPU and copied to `cuda:0` once before any timing.
4. Correctness first. For every shape, every candidate's output is compared with a float64 CPU computation of the same formula inside the tolerances above, and the largest difference between the existing and the new kernel is recorded. A failed comparison stops the run.
5. Candidates.
   - `E`: the existing kernel, `_forward_study` with `kernel=0`.
   - `N`: the new kernel, `kernel=1` with the switch at 32.
   - `C`: the eager composition, the CPU study's segmented stable softmax from [examples/pool_baselines.py](../examples/pool_baselines.py) on the same device. Before it, tensor operations check the same contract as native admission (offsets start at 0, end at N and never decrease, values and logits are finite and within `[-1000,1000]`), fold the checks into one flag and read it with one `.item()`, so the composition pays one host synchronization like the native call. In PyTorch 2.9.1 the offsets form of [`segment_reduce`](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/SegmentReduce.cpp) runs no check that synchronizes. Its one dimensional reductions call CUB's `DeviceSegmentedReduce`, and its two dimensional reduction runs [one thread per output element](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/SegmentReduce.cu) over the whole segment. In float32 the composition accumulates in float32 while both kernels accumulate in `double`. The CPU study kept that difference in view and so does this one.
   - `W` and `K`, for the sweep only: the new kernel with the switch at 4096, which is the warp path for every group, and at 0, which is the block path for every nonempty group.
6. Complete call scope, for `E`, `N` and `C`. Each sample synchronizes the device, reads `time.perf_counter_ns`, makes one call, synchronizes again and reads the clock. It includes admission with its host synchronization, allocation and the launch.
7. Kernel only scope, for `E` and `N`, and for `W` and `K` in the sweep. The times come from the event pairs inside `_forward_study`, after one admission. Before each block of timed launches the operation enqueues a spin kernel that holds the stream while the host enqueues the whole block, so no event pair can contain time the GPU spent waiting for the host. If the spin has already ended when the host finishes, the operation spins longer and runs the block again. The record keeps the span of each block beside the sum of its pairs as a check on that.
8. Repeats. 20 warmup calls or launches per candidate and shape, then 5 rounds with the candidates in a rotated order and 50 samples per candidate in each round. That gives 250 samples per candidate, shape and scope, reported as the median with the 5th and 95th percentiles.
9. Profile. If Nsight Compute is installed and allowed to read the performance counters, one profile of the kernel behind the worst miss. Otherwise the record says it was unavailable.
10. Output. A script under `examples` that exits 0 and writes a new JSON file under `evidence`. No existing evidence file changes.

## Shapes

The eight shapes of the [CPU study](../docs/cpu-study.md) keep their lengths, widths and dtypes. Six more sit at the documented bounds of `N<=4096`, `1<=D<=128` and `0<=B<=128`.

| Case | Group lengths | D | dtype | New kernel path |
| --- | --- | --- | --- | --- |
| Empty batch | `[]` | 8 | float32 | no launch |
| Empty groups | `[0,0,0,0]` | 8 | float64 | 4 blocks return at once |
| Singletons | 128 groups of 1 | 8 | float32 | warp |
| Many short | 128 groups of 4 | 16 | float32 | warp |
| Balanced | 32 groups of 32 | 32 | float32 | warp |
| Skewed | `[0] + [1]*14 + [1000]` | 32 | float32 | warp for the singletons, block for 1000 |
| One long | `[4096]` | 16 | float64 | block |
| Wide | 8 groups of 64 | 128 | float64 | block |
| Full batch float32 | 128 groups of 32 | 128 | float32 | warp |
| Full batch float64 | 128 groups of 32 | 128 | float64 | warp |
| One full group | `[4096]` | 128 | float64 | block |
| Narrowest full batch | 128 groups of 32 | 1 | float32 | warp |
| Skewed full batch | `[1]*127 + [3969]` | 128 | float32 | warp for the singletons, block for 3969 |
| Widest singletons | 128 groups of 1 | 128 | float32 | warp |

The sweep uses float32 batches of equal groups, `L` in 8, 16, 32, 64, 128 and 256, with `B = min(128, 4096 / L)` groups, at `D` of 8 and of 128.

## Predictions

These rest on six assumptions, written down so that a miss can be traced to one of them.

1. Each group runs on its own SM, so a batch costs about as much as its slowest group.
2. Double arithmetic dominates at 1/64 of the float rate. A warp instruction costs about the same issue time with one active lane as with 32, and one warp can keep its SM's FP64 units busy.
3. A `double` exponential takes a few dozen double instructions, so computing the weights costs more than finding the maximum.
4. Every timed launch carries a fixed device cost that is the same for both kernels, which pushes small kernels toward the 10 percent band.
5. Admission reads all `N*D` values one at a time in one thread, with a double comparison for each. I expect that scan alone to cost about as much as the whole composition near sixteen thousand values, which is the size of Widest singletons, less below that and more above it.
6. Each eager operation from Python costs about the same host time on Windows, so the composition's complete call hardly depends on the shape until one of its kernels runs long.

`N < E` means the median of `N` is more than 10 percent below the median of `E`. `N ≈ E` means the two medians are within 10 percent of the smaller one. A prediction holds when every relation in it holds. Otherwise it is a miss, and the Results section names the relation that failed with a reason, or with the words not explained.

| Case | Kernel only | Complete call |
| --- | --- | --- |
| Empty batch | no kernel runs | `E ≈ N < C` |
| Empty groups | `N ≈ E` | `E ≈ N < C` |
| Singletons | `N ≈ E` | `E ≈ N < C` |
| Many short | `N < E` | `N ≈ E < C` |
| Balanced | `N < E` | `C < N < E` |
| Skewed | `N < E` | `C < N < E` |
| One long | `N < E` | `C < N < E` |
| Wide | `N < E` | `C < N < E` |
| Full batch float32 | `N < E` | `C < N ≈ E` |
| Full batch float64 | `N < E` | `C < N ≈ E` |
| One full group | `N < E` | `C < N < E` |
| Narrowest full batch | `N < E` | `N < E < C` |
| Skewed full batch | `N < E` | `C < N < E` |
| Widest singletons | `N < E` | `N ≈ E ≈ C` |

The reasons, case by case.

1. Empty batch. Neither kernel launches, so both native routes run the same admission and allocation. The composition still issues its admission and the operations of its empty branch.
2. Empty groups and Singletons. Four empty blocks cost only the launch. With one item per group the warp path leaves 31 lanes idle and its butterflies have nothing to combine, while the existing thread computes two exponentials and one row. I expect the fixed launch cost to hide the difference.
3. Many short, Balanced, Narrowest full batch and both Full batches. The warp path removes the serial loop over items and computes each exponential once, where the existing thread computes it twice and walks every column of every item alone.
4. Skewed, One long, One full group and Skewed full batch. One long group decides the existing kernel's time. The block path spreads that group over 256 threads, but the group still sits on one SM, which is the cost of not splitting it. Wide has eight equal groups of 64, each on the block path, while the existing thread walks 64 rows of 128 columns alone.
5. Widest singletons. One item per group is little work for either kernel, but each item has 128 columns, and the existing thread walks all of them alone. I expect that to be enough for `N < E` even after the launch cost.
6. Complete calls. Admission is identical for `E` and `N`, so `N` pulls ahead only where the existing kernel's own time is a visible share of the call. Well above sixteen thousand values the composition's admission and its small kernels finish first, because its admission runs across the whole card while the native scan runs in one thread. Narrowest full batch holds 4096 values and Many short 8192, so their native admission stays cheaper than the composition. Widest singletons holds 16384, right at the point I expect the two to meet, so I expect all three routes within 10 percent of each other.

The sweep, kernel only, `W` for the warp path on every group and `K` for the block path on every group:

| L | B | D of 8 | D of 128 |
| --- | --- | --- | --- |
| 8 | 128 | `W ≈ K` | `W < K` |
| 16 | 128 | `W ≈ K` | `W ≈ K` |
| 32 | 128 | `W ≈ K` | `W ≈ K` |
| 64 | 64 | `W ≈ K` | `K < W` |
| 128 | 32 | `K < W` | `K < W` |
| 256 | 16 | `K < W` | `K < W` |

With narrow rows the warp path is short of independent loads and the block path is short of work, so I expect them to stay close until the warp path has several items per lane. With 128 columns the block path's final step adds 8 warp partials for each of the 128 columns, which I expect to cost it the shortest groups, while its eight warps hide memory latency once each lane of a lone warp would walk 64 rows or more. If the last part of assumption 2 is wrong and one warp cannot reach all of an SM's FP64 throughput, the block path will win the 128 column side by more than this table expects, and the switch at 32 will look too high.

Two more predictions about the numbers themselves. Two runs of `N` on the same inputs give identical bytes. The largest difference between `E` and `N` is at most one unit in the last place of the float32 output. In float64 it grows with the length of the group, and I expect it to stay below `1e-13` on every shape here, far inside the documented tolerance.

## Limits

The study measures one card in one machine with one driver, one toolkit and the bounded sizes above, using the timing method above. It says nothing about other GPUs, other sizes or a general speed advantage, and the companion still claims none. The backward kernels stay as they are. The single thread admission scan stays as it is, and I expect the study to show it as the largest cost of a complete call on most shapes.

Implementation and verification use AI coding assistance, consistent with [NOTICE](NOTICE).

## Results

The study ran once, on November 22, 2026 at 15:44 UTC, from `examples/forward_study.py` at revision 0c64e74, whose `cuda` tree differs from the kernel's revision a6a38e9 only by that script. Its record is [evidence/forward-kernel-study-windows-sm89-20261122.json](evidence/forward-kernel-study-windows-sm89-20261122.json). The predictions above were committed in 95b00b8, before any timing run. The record names the device, the RTX 4090 with driver 621.24 and 128 SMs, and its clocks, which stayed at 2865 MHz for the SMs and 10701 MHz for memory, in P0, before and after every case. Nsight Compute was not on PATH, so no profile ran. The build and test log of the same run, which the record does not hold, shows the rest: the wheel was built with NVCC 12.8.93 and the MSVC 14.44 toolset and installed into a fresh acceptance environment, where the whole CUDA suite passed twice before the study started, 975 passed and 4 skipped with no `RAGGED_POOL_CUDA_` variable, and the same with `RAGGED_POOL_CUDA_FORWARD=adaptive`.

The record counts 32 of the 42 predictions as held. Every kernel only prediction on the fourteen shapes held. Ten failed in the record's count: four complete call predictions and six in the sweep. The record judges only the bound of the float64 prediction about differences, and that prediction also said the difference grows with the length of the group, which did not happen. By the rule above that a prediction holds only when all of it holds, that makes 31 of 42. Each miss is named below.

### What the measurement stood on

One part of the protocol did not hold in full. Item 2 asks for a card with no other work on it. The script refuses to time above 30 percent, and its five readings before the start were 22, 10, 9, 12 and 10 percent, so other work was on the card when the run began. The record does not say what that work was or how long it lasted. The tails suggest it stayed. Most kernels with medians of 5 to 13 microseconds have 95th percentiles between 170 and 270 microseconds, while every kernel with a median above 19 microseconds keeps its 95th percentile within 20 percent of the median. That pattern fits short launches that sometimes wait behind the other work, though that cause has not been shown. This note reads the medians, which tails of that size move very little, and every number here was measured beside that background work.

Kernel only times in the record fall mostly on steps of about 1.02 microseconds. Below about 10 microseconds two medians one step apart already differ by more than 10 percent, so the band in the predictions cannot judge kernels that short.

### Kernel only

Microseconds, the median with the 5th and 95th percentiles in brackets.

| Case | E | N | Predicted | Result |
| --- | --- | --- | --- | --- |
| Empty batch | 2.0 (1.0 to 13.5) | 2.0 (1.0 to 11.5) | no kernel runs | |
| Empty groups | 4.1 (3.1 to 202.3) | 4.1 (3.1 to 202.3) | `N ≈ E` | held |
| Singletons | 6.1 (5.1 to 219.3) | 6.1 (5.1 to 221.3) | `N ≈ E` | held |
| Many short | 11.3 (10.2 to 140.8) | 6.1 (5.1 to 205.9) | `N < E` | held |
| Balanced | 80.9 (79.9 to 81.4) | 11.3 (11.3 to 228.4) | `N < E` | held |
| Skewed | 2336.8 (2335.7 to 2776.3) | 89.1 (88.1 to 89.1) | `N < E` | held |
| One long | 6196.2 (5983.2 to 7016.2) | 133.1 (132.1 to 134.1) | `N < E` | held |
| Wide | 437.2 (436.2 to 437.2) | 10.2 (9.2 to 224.3) | `N < E` | held |
| Full batch float32 | 242.7 (242.7 to 243.7) | 12.3 (11.3 to 227.3) | `N < E` | held |
| Full batch float64 | 221.2 (221.2 to 222.7) | 11.3 (11.3 to 261.3) | `N < E` | held |
| One full group | 28836.3 (27988.0 to 29860.7) | 245.8 (244.7 to 246.8) | `N < E` | held |
| Narrowest full batch | 28.7 (27.6 to 28.7) | 6.1 (5.1 to 179.7) | `N < E` | held |
| Skewed full batch | 29413.3 (28422.0 to 30354.3) | 340.0 (338.9 to 341.0) | `N < E` | held |
| Widest singletons | 13.3 (13.3 to 202.3) | 5.1 (5.1 to 193.0) | `N < E` | held |

The new kernel's median is lower on 11 of the 14 shapes. It ties on Empty batch, where no kernel runs, and on Empty groups and Singletons. The ratio runs from 1.9 on Many short to 117 on One full group, where one thread walked 4096 rows of 128 columns alone and 256 threads now share them.

### Complete call

| Case | E | N | C | Predicted | Result |
| --- | --- | --- | --- | --- | --- |
| Empty batch | 29.4 (28.2 to 148.6) | 28.9 (26.7 to 44.1) | 365.1 (334.2 to 696.6) | `E ≈ N < C` | held |
| Empty groups | 39.2 (36.6 to 85.0) | 43.7 (35.5 to 117.9) | 468.1 (352.7 to 862.8) | `E ≈ N < C` | missed `E ≈ N` |
| Singletons | 83.0 (78.8 to 284.3) | 82.8 (78.8 to 321.0) | 668.8 (589.9 to 1147.9) | `E ≈ N < C` | held |
| Many short | 378.4 (354.4 to 698.6) | 363.0 (350.1 to 658.4) | 644.9 (587.2 to 1089.5) | `N ≈ E < C` | held |
| Balanced | 1566.5 (1326.1 to 1863.5) | 1551.2 (1262.3 to 1757.7) | 701.5 (599.0 to 1169.3) | `C < N < E` | missed `N < E` |
| Skewed | 4055.0 (3883.0 to 4452.7) | 1625.8 (1334.8 to 1814.1) | 707.9 (608.9 to 1089.1) | `C < N < E` | held |
| One long | 9759.5 (9409.1 to 10276.6) | 3367.8 (3151.7 to 3717.4) | 870.5 (767.8 to 1389.9) | `C < N < E` | held |
| Wide | 3533.1 (3393.8 to 3927.4) | 3116.5 (2856.8 to 3461.7) | 658.0 (585.8 to 1074.9) | `C < N < E` | held |
| Full batch float32 | 20158.9 (19691.5 to 21026.2) | 19780.2 (19450.5 to 20571.6) | 747.8 (610.0 to 1311.1) | `C < N ≈ E` | held |
| Full batch float64 | 22317.8 (21852.5 to 23156.1) | 22093.2 (21660.1 to 23180.5) | 786.9 (616.4 to 1327.6) | `C < N ≈ E` | held |
| One full group | 51241.2 (50255.7 to 53637.4) | 22513.8 (21868.7 to 23635.6) | 960.0 (809.1 to 1510.2) | `C < N < E` | held |
| Narrowest full batch | 367.2 (352.7 to 731.4) | 353.5 (332.5 to 709.2) | 697.2 (583.2 to 1146.4) | `N < E < C` | missed `N < E` |
| Skewed full batch | 49231.6 (48566.9 to 50523.4) | 20329.4 (19882.6 to 21156.2) | 836.3 (708.5 to 1347.1) | `C < N < E` | held |
| Widest singletons | 691.3 (636.7 to 1035.3) | 791.0 (632.5 to 1054.9) | 690.2 (596.3 to 1149.8) | `N ≈ E ≈ C` | missed `N ≈ E` and `N ≈ C` |

The composition's complete call stays between about 0.4 and 1 millisecond on every shape, while the native call's time outside the kernel grows with the number of values, as assumption 5 expected of the single thread admission scan. The record does not time admission on its own, so that attribution rests on the assumption and on how the time scales. The two routes meet at Widest singletons, the 16384 value shape, where `E ≈ C` held. Above that the composition is faster on every shape. On Full batch float32 and Full batch float64 about 20 to 22 milliseconds of the native call go to everything but the kernel, against a new kernel of 11 to 12 microseconds.

### Sweep, kernel only

| L | D | W | K | Predicted | Result |
| --- | --- | --- | --- | --- | --- |
| 8 | 8 | 6.1 (5.1 to 173.1) | 7.2 (6.1 to 197.6) | `W ≈ K` | missed |
| 8 | 128 | 7.2 (6.1 to 180.6) | 7.2 (6.1 to 176.8) | `W < K` | missed |
| 16 | 8 | 6.1 (5.1 to 172.6) | 7.2 (6.1 to 174.1) | `W ≈ K` | missed |
| 16 | 128 | 9.2 (8.2 to 179.3) | 8.2 (7.2 to 195.2) | `W ≈ K` | missed |
| 32 | 8 | 7.2 (6.1 to 204.8) | 7.2 (7.2 to 221.7) | `W ≈ K` | held |
| 32 | 128 | 12.3 (11.3 to 269.2) | 9.2 (8.2 to 253.0) | `W ≈ K` | missed |
| 64 | 8 | 9.2 (8.2 to 209.9) | 8.2 (7.2 to 211.2) | `W ≈ K` | missed |
| 64 | 128 | 19.5 (18.4 to 20.5) | 11.3 (11.3 to 228.4) | `K < W` | held |
| 128 | 8 | 13.3 (12.3 to 219.5) | 9.2 (9.2 to 196.6) | `K < W` | held |
| 128 | 128 | 33.8 (32.8 to 33.8) | 16.4 (16.4 to 227.3) | `K < W` | held |
| 256 | 8 | 20.5 (19.5 to 21.5) | 13.3 (12.3 to 199.2) | `K < W` | held |
| 256 | 128 | 62.5 (61.4 to 62.5) | 27.6 (26.6 to 28.3) | `K < W` | held |

### The misses and their reasons

1. Empty groups, `E ≈ N` in the complete call. The medians are 39.2 and 43.7 microseconds, 11 percent apart, while both kernels take 4.1 microseconds on their own. Two of the five rounds of `N` came in at 52 and 53 microseconds and the other three near 39, and one round of `E` came in near 50. The relation failed inside that scatter between rounds. What caused the slow rounds is not explained.
2. Balanced, `N < E` in the complete call. The new kernel saves 70 microseconds, but the rest of the call, which assumption 5 puts mostly on admitting 32768 values, takes about 1.5 milliseconds, so the saving is under 5 percent of the call. The prediction took the existing kernel's share of the call to be large enough to show, and it is not.
3. Narrowest full batch, `N < E` in the complete call. The same reason at a smaller size: the kernel saves about 23 microseconds of a call near 360, which is under the 10 percent the relation needs.
4. Widest singletons, `N ≈ E` and `N ≈ C` in the complete call. The median of `N` is 14 percent above `E`, although its own kernel is 8 microseconds faster and the two 5th percentiles are 632.5 and 636.7. The medians of single rounds run from 669 to 797 microseconds for `E` and from 661 to 815 for `N`, about 20 percent, twice the band. The relations failed inside that scatter, and its cause is not explained.
5. The sweep at 8 and 16 items with 8 columns, and at 16 items with 128 columns and 64 items with 8 columns, each `W ≈ K`. In every one the medians are one timer step apart, and with kernels of 6 to 9 microseconds one step is more than 10 percent. A gap of one step fails the band at this size, so the verdict turns on whether both medians land on the same step, as they did at 32 items with 8 columns, where `W ≈ K` held.
6. The sweep at 8 items with 128 columns, `W < K`. Both medians are 7.2 microseconds. The block path's final step was expected to cost it the shortest groups, and any such cost is smaller than one step of the clock.
7. The sweep at 32 items with 128 columns, `W ≈ K`. The block path takes 9.2 microseconds against 12.3 for the warp path, three steps apart and 25 percent faster. With 128 columns the block path is already ahead at 32 items, and one step ahead at 16, so the switch at 32 is too high for wide rows on this card. This matches the failure the sweep paragraph named in advance. That paragraph gives two mechanisms that fit it: one warp may not reach all of an SM's FP64 throughput at that width, and eight warps hide memory latency that a lone warp cannot. No profile ran, so the record cannot tell them apart. The sweep's row at 32 items and 128 columns has the same shape as Full batch float32, so on that shape the block path would likely take about 9.2 microseconds where the switch at 32 gives the warp path 12.3. Moving the switch, or letting it depend on the width, is a design change for a later item.
8. The float64 prediction about differences, its clause that the difference grows with the length of the group. The record scores only the bound, which held. The largest difference, 5.6e-16, is on Full batch float64 with groups of 32 and on Wide with groups of 64, not on the two shapes with 4096 items. The existing thread's long serial sum was expected to gather the most rounding error. The record holds only the largest difference for each shape, so why that did not happen is not explained.

### The numbers themselves

Two runs of `N` on the same inputs gave identical bytes on all 14 shapes. On every float32 shape among them the two kernels gave identical bytes, which is stronger than the one unit in the last place the prediction allowed. In float64 the largest difference between them is 5.6e-16, below the predicted 1e-13, and every candidate's float64 output stays within 6.7e-16 of the same computation in float64 on the CPU, far inside the documented absolute tolerance of 2e-12. Every output of the sweep was within the float32 tolerance of the float64 computation as well.

Two expectations in [What carries over](#what-carries-over-and-what-changes) did not hold as written. Counted in units of the last place of each output, the float64 differences reach 12288 on Full batch float64, because some outputs are smaller than 1e-3, so a difference of 5.6e-16 is many units of a small number. Outputs that small are weighted sums of values of both signs that nearly cancel, which is an interpretation and not something the record shows. The second expectation is the growth with the length of the group, the eighth miss above.

### What this shows

On this card the new kernel's own time is lower than the existing kernel's on 11 of the 14 shapes, from 1.9 times on Many short to 117 times on One full group, and it changes no float32 output. A complete call is now mostly time outside the kernel, which the limits above expected the single thread admission scan to take, and above about 16384 values the eager composition still finishes first. Nothing here is a general speed claim. It is one card in one machine, one driver, one toolkit, the bounded sizes above and other work on the card during the run. Whether the new kernel becomes the default for `pool` waited on a Compute Sanitizer run of this binary. That run came later, and [Compute Sanitizer](#compute-sanitizer) reports it.

## A switch that follows the width

The sweep above put the block path ahead at 32 items with 128 columns, where the switch at 32 still sent each group down the warp path, and the shape of Full batch float32 sits right there. This section gives `pool` a switch that depends on the width and fixes how the next run measures it. Everything in it above its own Results was written and committed before that run.

### What the sweep showed

Count the rows one lane of the lone warp walks in the accumulation. The warp runs `32 / R` item slots side by side, where `R` is the number of lanes that share a row, so a group of `L` items gives each lane `ceil(L * R / 32)` rows. `R` is 8 with 8 columns and 32 with 128 columns. Set the two halves of the sweep side by side by that count, in microseconds from the record above:

| Rows per lane | 8 columns: L | W | K | 128 columns: L | W | K |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 8 | 6.1 | 7.2 | | | |
| 4 | 16 | 6.1 | 7.2 | | | |
| 8 | 32 | 7.2 | 7.2 | 8 | 7.2 | 7.2 |
| 16 | 64 | 9.2 | 8.2 | 16 | 9.2 | 8.2 |
| 32 | 128 | 13.3 | 9.2 | 32 | 12.3 | 9.2 |
| 64 | 256 | 20.5 | 13.3 | 64 | 19.5 | 11.3 |
| 128 | | | | 128 | 33.8 | 16.4 |
| 256 | | | | 256 | 62.5 | 27.6 |

At the same number of rows the warp path takes the same time at both widths, or one timer step more with 8 columns, although each lane holds one column there and four with 128 columns. Both widths tie at 8 rows and put the block path ahead from 16 rows on. Past that the warp path adds about 0.22 microseconds a row at both widths: 7.2 microseconds over the 32 rows from 128 to 256 items with 8 columns, and 28.7 over the 128 rows from 128 to 256 items with 128 columns. That is about 640 cycles at the recorded 2865 MHz. The interpretation here is that a lone warp waits on the loads and the dependent double additions of each row, so the number of columns a lane holds matters little and the number of rows it walks decides. No profile ran, so that cause is not shown.

The same table says the maximum and the weights cost the warp path little at these sizes. At 64 rows the warp walks 8 items a lane in those phases with 8 columns and 2 with 128 columns, and the two times differ by one step.

### The rule

`pool` with `adaptive` now sends a group down the warp path while each lane walks at most 8 rows and the group holds at most 32 items:

```text
switch(D) = min(32, 8 * 32 / R)    with R = row_lanes(D)
```

That is 32 for `D <= 8`, 16 for `9 <= D <= 16` and 8 for `D >= 17`. The cap at 32 keeps the property the first design chose, that the maximum and the weights give each lane at most one item. The table above suggests those two phases cost the warp path little even when a lane walks several items, so the cap may be stricter than it needs to be. But no row in it has the warp path ahead while a lane walks more than one item in those phases, so the cap stays and the sweep tests it. Nothing changes for `D <= 8`. `_forward_study` keeps its explicit `switch_length`, so the switch at 32 can still be run and every comparison above can be repeated.

Of the fourteen shapes, three change path: Balanced, with 32 columns and groups of 32, and both Full batches, with 128 columns and groups of 32, move to the block path. Every other shape keeps its paths.

The CUDA suite checks `pool` against this rule for every width from 1 to 128. `test_public_pool_takes_the_path_the_width_rule_names` builds one float64 group whose result shows which path ran: 1000, -1000 and `2**-50` placed so that one path adds the tiny value to 1000, where it rounds away, and the other lets 1000 and -1000 cancel first. It checks one item past the switch for every width and the switch itself for widths 2 to 16. For `D = 1` and for `D >= 17`, both paths add the items of a group at the switch in the same order, so the choice there cannot change any output and the test cannot see it.

### How the next run measures it

The same script and protocol as above: the same seed, warmups, rounds and samples, event pairs behind the stream hold, and the same refusal to time when any of five utilization readings before the start exceeds 30 percent. Three things are added.

1. A new candidate `A`, the new kernel with the switch `pool` now uses for the case's width, is timed kernel only beside `E` and `N` on the fourteen shapes. The rotation now runs over three candidates. The complete call still times `E`, `N` and `C`.
2. The sweep gains widths 1, 16, 32 and 64 at the same six lengths, so it has 36 rows. The new rows are drawn after every earlier case, so the twelve rows above get the same values and logits they had.
3. The record is a new file under `evidence` with schema 2. No existing evidence file changes. The predictions of 95b00b8 are judged again on the same cases and counted apart from the predictions below.

### Predictions for the switch

1. On every one of the 36 sweep rows, the path the rule picks is no slower than the other path: its median is at most the other median, judged in twentieths of a microsecond, so a tie holds. This is the check the queue item names.
2. Kernel only, `A < N` on Balanced, Full batch float32 and Full batch float64, the three shapes the rule moves to the block path. The sweep row at 32 items with 128 columns gave 9.2 against 12.3 microseconds.
3. Kernel only, `A ≈ N` on the ten other shapes where a kernel runs. There `A` and `N` launch the same kernel with the same paths, so these ten are a control that shows how far two identical launches land apart.

Where I expect a miss to come from, if one comes. The rows at the switch itself sit near a tie: 32 items with 1 and 8 columns, 16 items with 16 columns, and 8 items with 32, 64 and 128 columns. Moving one timer step there fails the first prediction, and the Results will say whether a step is all it was. The rows with one column are the other risk. A lone warp there walks only 2 rows at 64 items, so if rows were the whole story the warp path would win, and the cap sends those groups to the block path. If the warp path wins at 64 items or more with one column, the cap is too low for narrow rows, and lifting it is a later item. The control in prediction 3 has kernels of 4 to 6 microseconds on several shapes, where one step already breaks the 10 percent band, so a miss there would be the timer and not the kernel.

### Limits of the switch

The sweep covers float32 and the widths 1, 8, 16, 32, 64 and 128, so `R` of 2 and 4 is not measured, and neither is any width between the ones listed. The rule rests on one card and one run of the sweep, with the conditions the first run states. It changes only which path the new kernel takes. The existing kernel stayed the default for `pool` until the complete call study in [COMPLETE_CALL.md](COMPLETE_CALL.md), and the backward kernels stay as they are.

### Results of the switch

The run took place once, on November 22, 2026 at 23:28 UTC, from `examples/forward_study.py` at revision 14980dc, the commit that holds the rule and the predictions above. Its record is [evidence/forward-switch-study-windows-sm89-20261122.json](evidence/forward-switch-study-windows-sm89-20261122.json). The build and test log of the same run, which the record does not hold, shows the wheel built with NVCC 12.8.93 and the Visual Studio 2022 Build Tools, and the whole CUDA suite passed twice before the study started: 1103 passed and 4 skipped with no `RAGGED_POOL_CUDA_` variable, and the same with `RAGGED_POOL_CUDA_FORWARD=adaptive`. The 128 tests beyond the first run's 975 are the width rule test, one for each width. The five utilization readings before the start were 19, 15, 18, 16 and 20 percent, under the limit of 30, so other work was on the card again, as in the first run. The record does not say what that work was. The build log read 33 percent at 17:27:30, about a minute before the suites started. All 26 cases of the first record drew the same data here, by their `data_sha256`. The record's `default_switch` field still reads 32. It names the switch of `N`, not the switch `pool` uses now.

46 of the 49 switch predictions held. All three `A < N` held, 9 of the 10 controls held, and the rule's check held on 34 of the 36 sweep rows.

Kernel only, microseconds, the median with the 5th and 95th percentiles in brackets.

| Case | N | A | Predicted | Result |
| --- | --- | --- | --- | --- |
| Empty batch | 2.0 (1.0 to 8.3) | 2.0 (1.0 to 9.3) | no kernel runs | |
| Empty groups | 4.1 (3.1 to 189.7) | 4.1 (3.1 to 202.8) | `A ≈ N` | held |
| Singletons | 6.1 (5.1 to 252.5) | 6.1 (5.1 to 207.4) | `A ≈ N` | held |
| Many short | 6.1 (5.1 to 204.8) | 6.1 (5.1 to 205.3) | `A ≈ N` | held |
| Balanced | 11.3 (11.3 to 210.2) | 9.2 (8.2 to 225.4) | `A < N` | held |
| Skewed | 89.1 (88.6 to 89.2) | 89.1 (88.1 to 89.1) | `A ≈ N` | held |
| One long | 133.1 (132.1 to 133.1) | 133.1 (132.1 to 133.1) | `A ≈ N` | held |
| Wide | 10.2 (9.2 to 298.1) | 10.2 (9.2 to 298.2) | `A ≈ N` | held |
| Full batch float32 | 12.3 (11.3 to 392.0) | 9.2 (8.2 to 557.5) | `A < N` | held |
| Full batch float64 | 11.3 (11.3 to 439.5) | 8.2 (8.2 to 573.4) | `A < N` | held |
| One full group | 245.8 (244.7 to 245.8) | 245.8 (244.7 to 246.8) | `A ≈ N` | held |
| Narrowest full batch | 6.1 (5.1 to 223.8) | 6.1 (5.1 to 202.5) | `A ≈ N` | held |
| Skewed full batch | 340.0 (338.9 to 341.5) | 340.0 (338.9 to 341.0) | `A ≈ N` | held |
| Widest singletons | 5.2 (5.1 to 207.1) | 6.1 (5.1 to 294.0) | `A ≈ N` | missed |

The sweep, kernel only, by width and then length. Rows a lane counts what one lane of the lone warp walks on the warp path, and the rule picks the warp path `W` when `L` is at most the switch.

| D | L | Rows a lane | Switch | W | K | Rule picks | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 1 | 32 | 6.1 (5.1 to 205.9) | 7.8 (7.2 to 183.0) | W | held |
| 1 | 16 | 1 | 32 | 6.1 (5.1 to 212.5) | 8.1 (7.2 to 212.6) | W | held |
| 1 | 32 | 1 | 32 | 6.1 (5.1 to 219.4) | 8.2 (7.2 to 205.8) | W | held |
| 1 | 64 | 2 | 32 | 6.1 (6.1 to 208.5) | 7.3 (7.2 to 212.5) | K | missed |
| 1 | 128 | 4 | 32 | 7.3 (7.2 to 225.8) | 8.2 (7.2 to 217.7) | K | missed |
| 1 | 256 | 8 | 32 | 10.2 (9.2 to 218.0) | 9.2 (8.2 to 207.4) | K | held |
| 8 | 8 | 2 | 32 | 6.1 (5.1 to 205.8) | 7.2 (6.1 to 209.1) | W | held |
| 8 | 16 | 4 | 32 | 6.1 (6.1 to 222.8) | 7.2 (6.1 to 262.0) | W | held |
| 8 | 32 | 8 | 32 | 7.2 (6.1 to 194.6) | 7.2 (7.2 to 214.8) | W | held |
| 8 | 64 | 16 | 32 | 9.2 (8.2 to 257.2) | 8.2 (7.2 to 298.2) | K | held |
| 8 | 128 | 32 | 32 | 22.5 (16.4 to 316.4) | 16.4 (11.3 to 540.6) | K | held |
| 8 | 256 | 64 | 32 | 20.5 (19.5 to 238.6) | 13.3 (12.3 to 301.2) | K | held |
| 16 | 8 | 4 | 16 | 6.1 (5.1 to 205.8) | 7.2 (6.1 to 194.1) | W | held |
| 16 | 16 | 8 | 16 | 7.2 (6.1 to 210.2) | 7.2 (6.1 to 222.2) | W | held |
| 16 | 32 | 16 | 16 | 9.2 (8.2 to 226.3) | 8.2 (7.2 to 264.3) | K | held |
| 16 | 64 | 32 | 16 | 12.3 (11.3 to 229.9) | 9.2 (8.2 to 206.1) | K | held |
| 16 | 128 | 64 | 16 | 18.5 (18.4 to 239.1) | 12.3 (11.3 to 229.4) | K | held |
| 16 | 256 | 128 | 16 | 32.8 (32.8 to 33.8) | 17.4 (17.4 to 234.5) | K | held |
| 32 | 8 | 8 | 8 | 7.2 (6.1 to 193.2) | 7.2 (6.1 to 206.5) | W | held |
| 32 | 16 | 16 | 8 | 8.2 (8.2 to 224.8) | 8.2 (7.2 to 224.8) | K | held |
| 32 | 32 | 32 | 8 | 11.3 (11.3 to 383.8) | 9.2 (8.2 to 291.2) | K | held |
| 32 | 64 | 64 | 8 | 18.4 (17.4 to 230.5) | 11.3 (10.2 to 277.0) | K | held |
| 32 | 128 | 128 | 8 | 31.7 (30.7 to 31.7) | 16.4 (15.4 to 239.4) | K | held |
| 32 | 256 | 256 | 8 | 58.4 (57.3 to 58.4) | 26.6 (26.6 to 27.6) | K | held |
| 64 | 8 | 8 | 8 | 7.2 (6.1 to 192.8) | 7.2 (6.1 to 223.2) | W | held |
| 64 | 16 | 16 | 8 | 9.2 (8.2 to 244.0) | 8.2 (7.2 to 224.4) | K | held |
| 64 | 32 | 32 | 8 | 12.3 (11.3 to 520.1) | 9.2 (8.2 to 413.2) | K | held |
| 64 | 64 | 64 | 8 | 19.5 (18.4 to 237.7) | 11.3 (11.3 to 291.7) | K | held |
| 64 | 128 | 128 | 8 | 32.8 (32.8 to 33.8) | 16.4 (16.4 to 261.3) | K | held |
| 64 | 256 | 256 | 8 | 61.4 (60.4 to 61.4) | 27.6 (26.6 to 27.6) | K | held |
| 128 | 8 | 8 | 8 | 7.2 (6.1 to 255.4) | 7.2 (6.2 to 261.5) | W | held |
| 128 | 16 | 16 | 8 | 9.2 (8.2 to 548.0) | 8.2 (7.2 to 292.5) | K | held |
| 128 | 32 | 32 | 8 | 12.3 (11.3 to 575.3) | 9.2 (8.2 to 519.5) | K | held |
| 128 | 64 | 64 | 8 | 19.5 (18.4 to 587.8) | 11.3 (11.3 to 568.1) | K | held |
| 128 | 128 | 128 | 8 | 33.8 (32.8 to 33.8) | 16.4 (16.4 to 584.8) | K | held |
| 128 | 256 | 256 | 8 | 62.5 (61.4 to 62.5) | 27.6 (26.6 to 28.7) | K | held |

On the twelve rows of the first sweep, the rule picked the faster or tied path every time, including the two rows where the switch at 32 had picked the slower one. Seven rows here are ones where the rule and the switch at 32 pick different paths: 32 items with 16 columns, and 16 and 32 items with 32, 64 and 128 columns. On six of them the block path the rule picks is one to three timer steps faster, and on the seventh, 16 items with 32 columns, the two tie.

Rows a lane held up as the axis for every width from 8 to 128, apart from the row at 128 items with 8 columns, which a later paragraph names. At 64 rows the warp path takes 18.4 to 20.5 microseconds at every one of those widths, and at each width that reaches them it takes 31.7 to 33.8 at 128 rows and 58.4 to 62.5 at 256 rows. One column is the exception, named in the first miss below.

### The misses of the switch and their reasons

1. One column at 64 and at 128 items, the rule's check. The rule picks the block path at 7.3 and 8.2 microseconds where the warp path took 6.1 and 7.3, about one timer step each time. At 256 items the block path leads again, 9.2 against 10.2. The rule keeps the first design's switch at 32 for one column because of its cap, so this is the miss the predictions named in advance: the cap is too low for one column. The same rows also show that rows alone do not explain the warp path at one column. At 8 rows it takes 7.2 microseconds with 8, 16, 32, 64 and 128 columns, where each lane walks one item in the maximum and the weights, but 10.2 with one column at 256 items, where it walks 8. The interpretation here is that those two phases cost a lone warp about three timer steps there, but no profile ran, so that cause is not shown. At the other widths the record does not show the same cost: at 64 rows, 8 items a lane cost one to two steps over 2 items, and at 128 rows, 8 items cost nothing over 4. So the sentence above, written before this run, that those phases cost the warp path little, does not hold at one column, and elsewhere it still stands on its own evidence. A switch that also counts the items a lane walks in those phases would be a later item, with its own predictions and run.
2. Widest singletons, `A ≈ N`. `A` and `N` launch the same kernel with the same paths there, and their medians are 6.1 and 5.2, one timer step apart. The medians of single rounds run from 5.1 to 6.1 for both. This is the timer, as the control was meant to show, and not the kernel.

One row needs a word although its prediction held. At 128 items with 8 columns the medians are 22.5 and 16.4 microseconds, against 13.3 and 9.2 in the first record. Its readings fit a lowered clock: the SM clock read 1365 MHz before that row and 2085 MHz after it, which was also the reading before the next row, while every other reading of the run was 2865 MHz. The record holds one reading before and one after each case, not the clock during the timing, and the 1365 MHz reading came with 18 percent utilization, so it may be an idle clock between cases. Why the row ran slower is therefore not shown. The next row, 128 items with 128 columns, repeated its first medians, and the rule still picked the faster path on the slow row.

### The first predictions, judged again

The same run judged the 42 predictions of 95b00b8 again on the same inputs. The record counts 32 as held, as in the first run, and the same ten cases missed. The growth clause of the float64 prediction fails again: the largest difference between `E` and `N` is 5.6e-16 on Wide and on Full batch float64, against 1.3e-16 and 2.8e-16 on the two shapes with 4096 items. By the rule that a prediction holds only when all of it holds, that makes 31 of 42 again. Widest singletons missed on `N ≈ C` and `E ≈ C` this time, where the first run missed on `N ≈ E` and `N ≈ C`. This time `C` was faster than both native calls in every round, with round medians from 678.7 to 766.0 microseconds against 811.6 to 892.6 for `E` and `N`, so the miss is a steady gap and not scatter. Its cause is not explained. Eleven of the twelve rows of the first sweep repeated both medians to the tenth of a microsecond. The twelfth is the row at 128 items with 8 columns above.

On every float32 shape `A` gave the same bytes as `N`, including Balanced and Full batch float32, where it takes the other path. On Full batch float64 the two differ by at most 5.6e-16, and `A` stays within 5.6e-16 of the same computation in float64 on the CPU, far inside the documented tolerance.

### What the switch shows

On this card, a switch that follows the width moved the three shapes with groups of 32 and 32 or more columns to the block path and cut their kernel times from 11.3 to 9.2, 12.3 to 9.2 and 11.3 to 8.2 microseconds, without changing a float32 output. Across the sweep the rule picked the faster or tied path on all 30 rows with 8 or more columns. With one column it gives up about one timer step at 64 and 128 items, which its cap causes. The run shares the first run's conditions: one card in one machine, other work on the card that the record does not name, unlocked clocks and one run. The lengths where the rule switches inside a width were not measured between the sweep's powers of two, so for 17 or more columns nothing here times 9 to 15 items, for 9 to 16 columns nothing times 17 to 31, and for 1 to 8 columns nothing times 33 to 63, the range around the one column miss. The existing kernel stayed the default for `pool` until the complete call study in [COMPLETE_CALL.md](COMPLETE_CALL.md). The Compute Sanitizer run that decision waited on came after this run, and [Compute Sanitizer](#compute-sanitizer) reports it.

## Compute Sanitizer

The decision about the default waited on a Compute Sanitizer run of the new binary. Compute Sanitizer 2025.1.0 ran twice in November over `tests/test_forward_kernel.py`, each time with `memcheck`, `racecheck` and `synccheck` against an installed build and with `--target-processes all`, through the elevated helper that switches the Windows debugger interface on for the run and off after it. The interface was absent before and after both runs.

1. November 22, 2026, the build of 0c64e74, whose `cuda` tree differs from the kernel's revision a6a38e9 only by the study script. Under `memcheck` all 163 tests passed with 0 errors, and under `synccheck` all 163 passed with 0 errors. Under `racecheck` the tool reported 0 hazards, 0 errors and 0 warnings, and 162 tests passed.
2. November 24, 2026, the build of 14980dc, whose device code was the code in [csrc/pool.cu](csrc/pool.cu) at the time and whose test file adds the 128 width tests. Under `memcheck` all 291 tests passed with 0 errors, and under `synccheck` all 291 passed with 0 errors. Under `racecheck` the tool reported 0 hazards, 0 errors and 0 warnings, and 290 tests passed.

The test that failed under `racecheck` both times is `test_environment_switch_selects_the_public_kernel_for_the_whole_process`, which starts child Pythons with a 300 second limit each. A child ran past that limit, the third one in the first run and the first one in the second, so the stall is not tied to `adaptive`. After the second run a probe started the same children in two rounds under `racecheck`, with a mark after every step. Six of them exited. The seventh printed the right answer and reached its last mark at 54.3 seconds, then did not exit within 1800 seconds. Racecheck reported 0 hazards in the probe too. So in the one stalled child the probe could see inside, every launch had finished before the stall, and this note counts the stall as a limit of the harness and not a finding about the kernels. Its cause is not known. The same test passed under `memcheck` and `synccheck` in both runs.

The records of both runs are local and not part of this repository: `run-sanitizer-20261122-192537.log` and `run-sanitizer-20261124-105947.log`, each with its `summary.json`, and the probe's `probe.json` beside the second. [Pull request 62](https://github.com/T92T1914/ragged-pool/pull/62) gives their numbers in full. The existing kernel stayed the default for `pool` after these runs, and whether the new kernel replaces it was a later decision that nothing here makes. The complete call study in [COMPLETE_CALL.md](COMPLETE_CALL.md) made it on December 15, 2026.

Two more runs followed in December, on the installed build of 295a60d, the commit that made this kernel the default with its rule for [narrow rows](#a-switch-for-narrow-rows). They ran `tests/test_forward_kernel.py` with the three test files of the parallel check, the adaptive backward and the study operations. On December 16 `memcheck` reported 0 errors and `racecheck` 0 hazards. On December 20 `synccheck` reported 0 errors. Every test of `tests/test_forward_kernel.py` passed under each tool. Among them are 128 tests, one for each width from 1 to 128, that check the path the narrow rule names for the public call, on both sides of the switch up to 16 columns and one item past it above that. The test that stalled in November is among them too and took 167 seconds under `racecheck` this time.

Three of the 507 tests failed under every tool on December 16, all in the other files. They read kernel launches from the PyTorch profiler, which could not start its CUDA tracing while a sanitizer tool was attached. The December 20 run left those three out and passed the other 504. The records of these two runs are [evidence/compute-sanitizer-windows-sm89-20261216.json](evidence/compute-sanitizer-windows-sm89-20261216.json) and [evidence/compute-sanitizer-windows-sm89-20261220.json](evidence/compute-sanitizer-windows-sm89-20261220.json), and [COMPLETE_CALL.md](COMPLETE_CALL.md#compute-sanitizer) names the three tests and the limits of both runs. The loop that adds the weighted rows was rewritten after these runs, and no run covers the new loop.

## A switch for narrow rows

The width rule's own record put the warp path ahead at one column with 64 and 128 items, where its cap at 32 items sent those groups down the block path. This section lifts the cap for narrow rows, adds the sweep rows that measure the change and fixes the predictions. Everything in it above its own Results was written and committed before the run that measures it.

### What the width rule's record showed

With one column, a lane of the lone warp walks as many rows in the accumulation as items in the maximum and the weights, `ceil(L / 32)` of each. From the record of the width rule, kernel only, medians in microseconds:

| L | Rows a lane | Items a lane | W | K |
| --- | --- | --- | --- | --- |
| 32 | 1 | 1 | 6.1 | 8.2 |
| 64 | 2 | 2 | 6.1 | 7.3 |
| 128 | 4 | 4 | 7.3 | 8.2 |
| 256 | 8 | 8 | 10.2 | 9.2 |

At 4 rows and one item a lane, 8 columns at 16 items and 16 columns at 8 items both took 6.1 on the warp path. At 8 rows and one item, each of the widths 8, 16, 32, 64 and 128 took 7.2. The interpretation here is that at one column the items in the maximum and the weights cost the warp path about one timer step at 4 a lane and about three at 8. No profile ran, so that cause is not shown. The block path stayed between 7.3 and 9.2 microseconds at one column across all six lengths. The crossover for one column therefore sits somewhere between 128 and 256 items, and the cap at 32 put it four to eight times too low.

### The narrow rule

`pool` with `adaptive` now keeps a group on the warp path while a lane walks at most 8 rows in the accumulation and at most 4 items in the maximum and the weights:

```text
switch(D) = min(128, 8 * 32 / R)    with R = row_lanes(D)
```

That is 128 for `D <= 2`, 64 for `D = 3` and `D = 4`, and the width rule's 32, 16 and 8 above that. Only widths 1 to 4 change. At two columns a lane walks 8 rows and 4 items at 128 items, and at four columns it walks 8 rows and 2 items at 64. Neither width has been timed, so for them the rule rests on the one column rows and on the rows of the wider widths. No shape among the fourteen changes path. Narrowest full batch is the only one with fewer than five columns, and its groups of 32 take the warp path under both rules. `_forward_study` keeps its explicit `switch_length`, so the earlier switches can still be run.

The path test now checks both the switch and one item past it for every width up to 16. With one column the witness tells the two paths apart at 128 and 129 items, where the width rule's switch at 32 sat below the shortest group that could show it.

### How the third run measures it

The same script and protocol as the two runs above: the same seed, warmups, rounds and samples and event pairs behind the stream hold. Five things change.

1. The sweep gains widths 2 and 4 at the six lengths, and for each of the widths 1, 2, 4, 8, 16, 32, 64 and 128 the five lengths `3S/4`, `S + 1`, `5S/4`, `3S/2` and `7S/4` around its switch `S`. That is 52 new rows and 88 in all. They are drawn after every earlier case, so the 50 cases of the second run keep their values and logits.
2. The candidate `A` uses the narrow rule. On the fourteen shapes it launches the same paths the width rule's `A` launched.
3. Each sweep row also records the path the width rule would pick there and whether that pick would have held. That comparison is recorded and not judged.
4. The record is a new file under `evidence` with schema 3. No existing evidence file changes. As in the second run, the predictions of 95b00b8 are judged again and counted apart.
5. The card is shared. The two runs above refused to time when any of five utilization readings before the start exceeded 30 percent. On November 24 the card read 52 to 61 percent at every sample of a watch of almost two hours with nobody at the console, so that refusal would not let this run start. This run times beside the ordinary load of a working desktop instead. It uses the same lock file, starts only with no game on the card and refuses only above 90 percent. The script now records the memory in use beside the utilization in the five readings before the start and before and after every case, and the record names its conditions as a working desktop. The Results give every number with that load stated. This item was added after the predictions and before the run.

### Predictions for the narrow rule

1. On every one of the 88 sweep rows, the path the rule picks is no slower than the other path: its median is at most the other median, judged in twentieths of a microsecond, so a tie holds. This is the check the change is for.
2. Kernel only, `A < N` on Balanced, Full batch float32 and Full batch float64, and `A ≈ N` on the ten other shapes where a kernel runs, as in the second run, because `A` launches the same paths there.

The rows where the narrow rule and the width rule pick differently are one column at 64, 96 and 128 items, two columns at 64, 96 and 128, and four columns at 48 and 64. The rule picks the warp path on all eight, and I expect it to hold on all eight.

Where I expect a miss to come from, if one comes. The rows nearest a tie by my reading of the earlier record are one column at 129, 160 and 192 items, two columns at 128, four columns at 64, eight columns at 33 and 40, sixteen columns at 17 and 20, and 32, 64 and 128 columns at 9 and 10. One timer step at any of them fails the first prediction, and the Results will say whether a step is all it was. If the warp path wins at 129 or 160 items with one column, the cap of 4 items is still too low there. If it loses at 128 items with two columns or at 64 with four, then the rule needs the width as well as the items, and that is a later item.

### Limits of the narrow rule

The sweep times float32 only, and the widths 1, 2, 4, 8, 16, 32, 64 and 128. Width 3 shares its switch with width 4 and is not timed, and neither is any other width between the ones listed. The rule rests on one card and, once measured, on one run beside a working desktop, as item 5 above says. It changes which path the new kernel takes for widths 1 to 4 and nothing else. The existing kernel stayed the default for `pool` until the complete call study in [COMPLETE_CALL.md](COMPLETE_CALL.md), and the backward kernels stay as they are. The two November runs in [Compute Sanitizer](#compute-sanitizer) covered the new kernel's device code, which this rule leaves as it is, and the two December runs there cover this rule's choice of path.

### Results of the narrow rule

The run took place once, on November 25, 2026 at 14:17 UTC, from `examples/forward_study.py` at revision d19305f. That commit adds item 5 above and the memory readings to the script. The rule and the predictions are in a4e946c, an ancestor committed on November 24, so both are older than the run. The record is [evidence/forward-narrow-study-windows-sm89-20261125.json](evidence/forward-narrow-study-windows-sm89-20261125.json). The build and test log of the same run, which the record does not hold, shows the wheel built with NVCC 12.8.93 and the Visual Studio 2022 Build Tools, and the whole CUDA suite passed twice before the study started: 1103 passed and 4 skipped with no `RAGGED_POOL_CUDA_` variable, and the same with `RAGGED_POOL_CUDA_FORWARD=adaptive`. All 50 cases of the second record drew the same data here, by their `data_sha256`. The record's `candidates` field still describes `A` as the switch from the width rule. It means the switch `pool` uses with `adaptive`, which `switch_rule` in the same record gives as the narrow rule.

The run was measured on a working desktop, as item 5 says, and the record's `conditions` field names it that way. The desktop ran its ordinary programs, and the card's process list, which was read just before the run and is not in the record, held no game. The five readings before the start were 14, 8, 4, 3 and 3 percent, with 6251 to 6266 MiB of the card's 24564 MiB in use, so the earlier limit of 30 percent would also have let this run start. Every case reads the card once before its timing and once after. Those 204 readings went from 18 to 100 percent with a median of 65.5, and from 6388 to 6441 MiB, but each one comes right after this run's own launches, so they cannot tell its load apart from the desktop's. The SM clock read 2865 MHz and the memory clock 10701 MHz at all 204, so no row ran at the lowered clock that one row of the second run read. The tails were much shorter than in the two runs before, though not rarer. Across the kernel only series with a median under 13 microseconds, the quartiles of the 95th percentile, by Python's `statistics.quantiles`, are 39.0, 44.0 and 49.9 microseconds here, against 206.0, 222.5 and 280.6 in the second run. The share of samples more than 2.5 microseconds above their series' median has quartiles of 26, 29 and 31 percent here, against 25, 26 and 28 percent there. So about one sample in four was slow in both runs, and only how slow changed. The record does not say why.

100 of the 101 switch predictions held. All three `A < N` held, all ten controls held, and the rule's check held on 87 of the 88 sweep rows.

Kernel only, microseconds, the median with the 5th and 95th percentiles in brackets.

| Case | N | A | Predicted | Result |
| --- | --- | --- | --- | --- |
| Empty batch | 2.0 (1.0 to 20.0) | 2.0 (1.0 to 13.3) | no kernel runs | |
| Empty groups | 4.1 (3.1 to 28.7) | 4.1 (3.1 to 30.7) | `A ≈ N` | held |
| Singletons | 6.1 (5.1 to 34.3) | 6.1 (5.1 to 59.9) | `A ≈ N` | held |
| Many short | 6.1 (5.1 to 38.0) | 6.1 (5.1 to 83.4) | `A ≈ N` | held |
| Balanced | 11.3 (11.3 to 43.0) | 9.2 (8.2 to 42.3) | `A < N` | held |
| Skewed | 89.1 (88.1 to 89.1) | 89.1 (88.1 to 89.1) | `A ≈ N` | held |
| One long | 133.1 (132.1 to 134.1) | 133.1 (132.1 to 134.1) | `A ≈ N` | held |
| Wide | 10.2 (9.2 to 57.1) | 10.2 (9.2 to 59.4) | `A ≈ N` | held |
| Full batch float32 | 12.3 (11.3 to 229.8) | 9.2 (8.2 to 176.7) | `A < N` | held |
| Full batch float64 | 11.3 (11.3 to 48.9) | 8.2 (8.2 to 51.2) | `A < N` | held |
| One full group | 245.8 (244.7 to 245.8) | 245.8 (244.7 to 245.8) | `A ≈ N` | held |
| Narrowest full batch | 6.1 (5.1 to 51.0) | 6.1 (5.1 to 34.8) | `A ≈ N` | held |
| Skewed full batch | 338.9 (335.9 to 340.0) | 338.9 (336.9 to 340.5) | `A ≈ N` | held |
| Widest singletons | 5.2 (5.1 to 35.8) | 5.1 (5.1 to 34.8) | `A ≈ N` | held |

The sweep, kernel only, by width and then length. Rows a lane and Items a lane count what one lane of the lone warp walks on the warp path, in the accumulation and in the maximum and the weights. The rule picks the warp path `W` when `L` is at most the switch. The last two columns give the path the width rule would have picked and whether that pick would have held. The record keeps them and does not judge them.

| D | L | Rows a lane | Items a lane | Switch | W | K | Rule picks | Result | Width rule picks | Width rule holds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 1 | 1 | 128 | 6.1 (5.1 to 37.1) | 7.2 (7.2 to 41.0) | W | held | W | yes |
| 1 | 16 | 1 | 1 | 128 | 6.1 (5.1 to 43.1) | 7.2 (7.2 to 41.0) | W | held | W | yes |
| 1 | 32 | 1 | 1 | 128 | 6.1 (5.1 to 42.1) | 7.2 (7.2 to 38.9) | W | held | W | yes |
| 1 | 64 | 2 | 2 | 128 | 6.1 (6.1 to 42.5) | 7.2 (7.2 to 44.3) | W | held | K | no |
| 1 | 96 | 3 | 3 | 128 | 7.2 (7.2 to 40.2) | 7.2 (7.2 to 42.5) | W | held | K | yes |
| 1 | 128 | 4 | 4 | 128 | 8.1 (7.2 to 47.0) | 8.2 (7.2 to 50.4) | W | held | K | no |
| 1 | 129 | 5 | 5 | 128 | 8.2 (8.2 to 44.0) | 8.2 (7.2 to 36.5) | K | held | K | yes |
| 1 | 160 | 5 | 5 | 128 | 8.2 (8.2 to 38.9) | 8.2 (7.2 to 76.2) | K | held | K | yes |
| 1 | 192 | 6 | 6 | 128 | 9.2 (8.2 to 38.5) | 8.2 (7.2 to 39.4) | K | held | K | yes |
| 1 | 224 | 7 | 7 | 128 | 10.2 (9.2 to 44.7) | 9.2 (8.2 to 40.1) | K | held | K | yes |
| 1 | 256 | 8 | 8 | 128 | 10.2 (9.2 to 53.9) | 9.2 (8.2 to 54.5) | K | held | K | yes |
| 2 | 8 | 1 | 1 | 128 | 6.1 (5.1 to 35.8) | 7.2 (7.2 to 38.0) | W | held | W | yes |
| 2 | 16 | 1 | 1 | 128 | 6.1 (5.1 to 36.4) | 7.2 (6.3 to 44.0) | W | held | W | yes |
| 2 | 32 | 2 | 1 | 128 | 6.1 (5.1 to 38.5) | 7.2 (6.2 to 36.8) | W | held | W | yes |
| 2 | 64 | 4 | 2 | 128 | 7.2 (6.1 to 44.0) | 7.2 (6.9 to 42.0) | W | held | K | yes |
| 2 | 96 | 6 | 3 | 128 | 8.2 (7.2 to 54.6) | 7.3 (7.2 to 43.2) | W | missed | K | yes |
| 2 | 128 | 8 | 4 | 128 | 8.2 (7.2 to 83.9) | 8.2 (7.2 to 50.2) | W | held | K | yes |
| 2 | 129 | 9 | 5 | 128 | 9.2 (8.2 to 44.0) | 8.2 (8.2 to 42.5) | K | held | K | yes |
| 2 | 160 | 10 | 5 | 128 | 9.2 (8.2 to 44.3) | 8.2 (8.2 to 38.4) | K | held | K | yes |
| 2 | 192 | 12 | 6 | 128 | 10.2 (9.2 to 47.8) | 9.2 (8.2 to 36.9) | K | held | K | yes |
| 2 | 224 | 14 | 7 | 128 | 11.3 (10.2 to 50.4) | 9.2 (8.2 to 38.9) | K | held | K | yes |
| 2 | 256 | 16 | 8 | 128 | 11.3 (10.2 to 49.8) | 9.2 (9.2 to 42.1) | K | held | K | yes |
| 4 | 8 | 1 | 1 | 64 | 6.1 (5.1 to 47.6) | 7.2 (6.1 to 50.4) | W | held | W | yes |
| 4 | 16 | 2 | 1 | 64 | 6.1 (5.1 to 42.7) | 7.2 (6.1 to 38.4) | W | held | W | yes |
| 4 | 32 | 4 | 1 | 64 | 6.1 (6.1 to 47.1) | 7.2 (6.1 to 48.8) | W | held | W | yes |
| 4 | 48 | 6 | 2 | 64 | 7.2 (7.2 to 45.3) | 7.2 (7.2 to 36.5) | W | held | K | yes |
| 4 | 64 | 8 | 2 | 64 | 7.2 (7.2 to 41.5) | 7.2 (7.2 to 44.0) | W | held | K | yes |
| 4 | 65 | 9 | 3 | 64 | 8.2 (7.3 to 40.1) | 8.2 (7.2 to 41.2) | K | held | K | yes |
| 4 | 80 | 10 | 3 | 64 | 8.2 (8.2 to 39.4) | 8.2 (7.2 to 36.9) | K | held | K | yes |
| 4 | 96 | 12 | 3 | 64 | 9.2 (8.2 to 45.6) | 8.2 (7.2 to 39.2) | K | held | K | yes |
| 4 | 112 | 14 | 4 | 64 | 10.2 (10.2 to 50.3) | 8.2 (7.2 to 40.5) | K | held | K | yes |
| 4 | 128 | 16 | 4 | 64 | 10.2 (9.2 to 41.5) | 8.2 (8.1 to 58.9) | K | held | K | yes |
| 4 | 256 | 32 | 8 | 64 | 14.3 (13.3 to 49.9) | 10.2 (10.2 to 49.2) | K | held | K | yes |
| 8 | 8 | 2 | 1 | 32 | 6.1 (5.1 to 42.0) | 7.2 (6.1 to 46.7) | W | held | W | yes |
| 8 | 16 | 4 | 1 | 32 | 6.1 (5.1 to 46.8) | 7.2 (6.1 to 47.8) | W | held | W | yes |
| 8 | 24 | 6 | 1 | 32 | 7.2 (6.1 to 46.2) | 7.2 (6.1 to 39.4) | W | held | W | yes |
| 8 | 32 | 8 | 1 | 32 | 7.2 (6.1 to 47.1) | 7.2 (7.2 to 50.7) | W | held | W | yes |
| 8 | 33 | 9 | 2 | 32 | 8.2 (7.2 to 39.0) | 8.2 (7.2 to 102.4) | K | held | K | yes |
| 8 | 40 | 10 | 2 | 32 | 8.2 (7.2 to 44.7) | 8.2 (7.2 to 44.6) | K | held | K | yes |
| 8 | 48 | 12 | 2 | 32 | 8.2 (8.2 to 39.4) | 8.2 (7.2 to 46.6) | K | held | K | yes |
| 8 | 56 | 14 | 2 | 32 | 9.2 (8.2 to 37.4) | 8.2 (7.2 to 42.1) | K | held | K | yes |
| 8 | 64 | 16 | 2 | 32 | 9.2 (8.2 to 48.3) | 8.2 (7.2 to 38.4) | K | held | K | yes |
| 8 | 128 | 32 | 4 | 32 | 13.3 (12.3 to 45.7) | 9.2 (9.2 to 46.2) | K | held | K | yes |
| 8 | 256 | 64 | 8 | 32 | 20.5 (19.5 to 21.5) | 13.3 (12.3 to 41.0) | K | held | K | yes |
| 16 | 8 | 4 | 1 | 16 | 6.1 (5.1 to 43.3) | 7.2 (6.1 to 41.5) | W | held | W | yes |
| 16 | 12 | 6 | 1 | 16 | 6.1 (6.1 to 38.4) | 7.2 (6.1 to 37.9) | W | held | W | yes |
| 16 | 16 | 8 | 1 | 16 | 7.2 (6.1 to 40.5) | 7.2 (6.1 to 41.1) | W | held | W | yes |
| 16 | 17 | 9 | 1 | 16 | 7.2 (6.1 to 89.6) | 7.2 (7.2 to 39.6) | K | held | K | yes |
| 16 | 20 | 10 | 1 | 16 | 7.2 (6.2 to 44.6) | 7.2 (7.2 to 48.1) | K | held | K | yes |
| 16 | 24 | 12 | 1 | 16 | 8.2 (7.2 to 112.4) | 7.2 (7.2 to 55.6) | K | held | K | yes |
| 16 | 28 | 14 | 1 | 16 | 8.2 (7.2 to 37.0) | 8.2 (7.2 to 37.9) | K | held | K | yes |
| 16 | 32 | 16 | 1 | 16 | 8.2 (8.2 to 33.2) | 8.2 (7.2 to 41.5) | K | held | K | yes |
| 16 | 64 | 32 | 2 | 16 | 12.3 (11.3 to 48.3) | 9.2 (8.2 to 46.3) | K | held | K | yes |
| 16 | 128 | 64 | 4 | 16 | 18.5 (18.4 to 19.5) | 12.2 (11.3 to 46.1) | K | held | K | yes |
| 16 | 256 | 128 | 8 | 16 | 32.8 (32.8 to 33.8) | 17.4 (17.4 to 18.4) | K | held | K | yes |
| 32 | 6 | 6 | 1 | 8 | 6.1 (6.1 to 43.8) | 7.2 (6.1 to 44.3) | W | held | W | yes |
| 32 | 8 | 8 | 1 | 8 | 7.2 (6.1 to 45.6) | 7.2 (6.1 to 36.4) | W | held | W | yes |
| 32 | 9 | 9 | 1 | 8 | 7.2 (6.1 to 44.0) | 7.2 (6.1 to 43.5) | K | held | K | yes |
| 32 | 10 | 10 | 1 | 8 | 7.2 (6.2 to 44.6) | 7.2 (6.1 to 39.4) | K | held | K | yes |
| 32 | 12 | 12 | 1 | 8 | 8.2 (7.2 to 54.0) | 7.2 (6.3 to 49.3) | K | held | K | yes |
| 32 | 14 | 14 | 1 | 8 | 8.2 (7.2 to 169.1) | 7.2 (7.2 to 76.1) | K | held | K | yes |
| 32 | 16 | 16 | 1 | 8 | 8.2 (8.2 to 37.9) | 8.2 (7.2 to 46.1) | K | held | K | yes |
| 32 | 32 | 32 | 1 | 8 | 11.3 (11.3 to 48.9) | 9.2 (8.2 to 38.9) | K | held | K | yes |
| 32 | 64 | 64 | 2 | 8 | 18.4 (17.4 to 31.2) | 11.3 (10.2 to 119.8) | K | held | K | yes |
| 32 | 128 | 128 | 4 | 8 | 30.8 (30.7 to 31.7) | 16.4 (15.4 to 41.1) | K | held | K | yes |
| 32 | 256 | 256 | 8 | 8 | 58.4 (57.3 to 58.4) | 26.6 (26.6 to 27.6) | K | held | K | yes |
| 64 | 6 | 6 | 1 | 8 | 6.1 (6.1 to 161.9) | 7.2 (6.1 to 123.4) | W | held | W | yes |
| 64 | 8 | 8 | 1 | 8 | 7.2 (6.1 to 47.6) | 7.2 (6.1 to 37.0) | W | held | W | yes |
| 64 | 9 | 9 | 1 | 8 | 7.2 (6.1 to 88.3) | 7.2 (6.1 to 36.4) | K | held | K | yes |
| 64 | 10 | 10 | 1 | 8 | 7.2 (7.2 to 48.2) | 7.2 (7.2 to 45.6) | K | held | K | yes |
| 64 | 12 | 12 | 1 | 8 | 8.2 (7.2 to 44.0) | 7.2 (7.2 to 50.2) | K | held | K | yes |
| 64 | 14 | 14 | 1 | 8 | 8.2 (7.2 to 35.5) | 8.2 (7.2 to 34.9) | K | held | K | yes |
| 64 | 16 | 16 | 1 | 8 | 8.2 (8.2 to 42.1) | 8.2 (7.2 to 42.7) | K | held | K | yes |
| 64 | 32 | 32 | 1 | 8 | 12.3 (11.3 to 56.1) | 9.2 (8.2 to 46.2) | K | held | K | yes |
| 64 | 64 | 64 | 2 | 8 | 19.5 (18.4 to 187.4) | 11.3 (10.2 to 231.3) | K | held | K | yes |
| 64 | 128 | 128 | 4 | 8 | 32.8 (32.8 to 33.8) | 16.4 (15.4 to 35.0) | K | held | K | yes |
| 64 | 256 | 256 | 8 | 8 | 61.4 (60.4 to 61.4) | 26.6 (26.6 to 27.6) | K | held | K | yes |
| 128 | 6 | 6 | 1 | 8 | 6.2 (6.1 to 83.5) | 7.2 (6.1 to 54.9) | W | held | W | yes |
| 128 | 8 | 8 | 1 | 8 | 7.2 (6.1 to 48.7) | 7.2 (6.1 to 51.3) | W | held | W | yes |
| 128 | 9 | 9 | 1 | 8 | 7.2 (6.1 to 73.5) | 7.2 (7.2 to 74.7) | K | held | K | yes |
| 128 | 10 | 10 | 1 | 8 | 7.2 (7.2 to 174.6) | 7.2 (7.2 to 169.1) | K | held | K | yes |
| 128 | 12 | 12 | 1 | 8 | 8.2 (7.2 to 38.9) | 8.2 (7.2 to 38.7) | K | held | K | yes |
| 128 | 14 | 14 | 1 | 8 | 8.2 (7.2 to 47.6) | 8.2 (7.2 to 115.1) | K | held | K | yes |
| 128 | 16 | 16 | 1 | 8 | 9.1 (8.2 to 42.1) | 8.2 (7.2 to 43.0) | K | held | K | yes |
| 128 | 32 | 32 | 1 | 8 | 12.3 (11.3 to 124.2) | 9.2 (8.2 to 45.1) | K | held | K | yes |
| 128 | 64 | 64 | 2 | 8 | 19.5 (18.4 to 20.5) | 11.3 (11.3 to 91.4) | K | held | K | yes |
| 128 | 128 | 128 | 4 | 8 | 32.8 (32.8 to 33.8) | 16.4 (16.4 to 43.8) | K | held | K | yes |
| 128 | 256 | 256 | 8 | 8 | 62.5 (61.4 to 62.5) | 27.6 (26.6 to 28.7) | K | held | K | yes |

On the eight rows where the narrow rule and the width rule pick differently, the narrow rule held on seven and the width rule would have held on six. With one column the warp path that the narrow rule picks took 6.1 against 7.2 microseconds at 64 items, tied at 96 and took 8.1 against 8.2 at 128, and at 64 and 128 the width rule's block path would have lost. With two columns the paths tied at 64 and 128 items, and at 96 the narrow rule lost, the miss below. With four columns they tied at 48 and 64. Across all 88 rows the narrow rule picked the faster or tied path on 87, and the width rule would have on 86.

Every row the predictions named as nearest a tie held: one column at 129, 160 and 192 items, two columns at 128, four columns at 64, eight columns at 33 and 40, sixteen columns at 17 and 20, and 32, 64 and 128 columns at 9 and 10. With one column the paths tied at 129 and 160 items, so nothing here says the cap of 4 items is too low. The warp path did not lose at 128 items with two columns or at 64 with four, where the paths tied.

### The miss of the narrow rule and its reason

1. Two columns at 96 items, the rule's check. The rule picks the warp path at 8.2 microseconds where the block path took 7.3, and the predictions did not name this row. The gap was steady. The warp path's median was 8.2 in each of the five rounds, and the block path's round medians ran from 7.25 to 8.2, four of them below 8.2. Counted by timer step, the warp path had 81 samples near 7.2 and 90 near 8.2, and the block path 127 and 51, so the real gap is a fraction of one step that the medians turn into a whole step. Only 171 of the warp path's 250 samples and 178 of the block path's sit near either step. The rest are slower, so each median falls near the 70th percentile of the samples near a step, and a small shift between the steps moves it by a whole step. At 128 items with two columns the medians tie at 8.2, but the same count gives 34 and 135 for the warp path against 52 and 116 for the block path, which leans the same way without crossing a step. At 64 items, where the medians tie at 7.2, the same count favors the warp path, with 88 samples near 6.1 against 12 for the block path. So with two columns the crossover lies between 64 and 96 items in this run, below the switch at 128. A lane walks 6 rows and 3 items at 96 items with two columns. Neither of those alone cost the warp path a step in this run: four columns at 48 items walk 6 rows and 2 items and tie, and one column at 96 items walks 3 rows and 3 items and ties. The interpretation here is that the rows and the items add up, so a rule that bounds each one alone lets two columns stay on the warp path too long. That is close to the case the predictions named, a loss at 128 items with two columns, though it came at 96 and not at 128. No profile ran, so the cause is not shown. A rule that counts both together would be a later item with its own predictions and run.

### The first predictions, judged again in the third run

The same run judged the 42 predictions of 95b00b8 again on the same inputs. The record counts 34 as held, against 32 in both earlier runs. The six sweep misses of the earlier runs missed again, and so did the complete call predictions of Balanced and Narrowest full batch, both on `N < E`, where `N` took 5.8 and 4.3 percent less time than `E` and the band asks for more than 10. Empty groups and Widest singletons, which missed in both earlier runs, held here. The growth clause of the float64 prediction fails again with the same numbers as before, 5.6e-16 on Wide and on Full batch float64 against 1.3e-16 and 2.8e-16 on the two shapes with one group of 4096 items. By the rule that a prediction holds only when all of it holds, that makes 33 of 42.

On every float32 shape `A` gave the same bytes as `N`. On Full batch float64 the two differ by at most 5.6e-16, as in the second run. Of the 36 sweep rows the second run timed, 23 repeated both medians to the tenth of a microsecond. The row at 128 items with 8 columns ran at 13.3 and 9.2 microseconds, the medians of the first record, and not at the 22.5 and 16.4 of the second.

### What the narrow rule shows

On this card, lifting the cap for narrow rows kept one column on the warp path up to 128 items. That took one timer step off at 64 items, 6.1 against 7.2 microseconds, and 0.15 microseconds at 128, where the medians are 8.05 and 8.2. On the fourteen shapes, where no path changed, `A` gave the same float32 bytes as `N`. The sweep checks each path against float64 math but does not compare the bytes of the two paths, so this run does not show whether moving a sweep row to the other path changed its output. Over the whole sweep the rule picked the faster or tied path on 87 of 88 rows, one more than the width rule would have. With two columns its switch at 128 is too high by this record. The block path was ahead by a fraction of a step at 96 items, where the medians show a whole step, and leaned the same way at 128. So the gain is one timer step on one row with one column and a fraction of a step on another, and the loss is a fraction of a step on one row with two columns, which its medians show as a whole step. This is one run on one card in one machine, measured on a working desktop with the load stated above and with unlocked clocks, and it times float32 only. Width 3 and the other widths between the ones listed are not timed. The existing kernel stayed the default for `pool` until the complete call study in [COMPLETE_CALL.md](COMPLETE_CALL.md), and the December runs in [Compute Sanitizer](#compute-sanitizer) cover this rule's choice of path.
