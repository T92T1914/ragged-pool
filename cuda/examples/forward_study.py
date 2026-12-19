"""Time the adaptive forward kernel against the existing kernel and the eager composition.

FORWARD_KERNEL.md fixed the protocol, the shapes and the predictions before this
script existed. It measures one card in one machine with one driver, one toolkit
and the bounded sizes of the companion, and it makes no general speed claim.
Every candidate is checked against float64 math on the CPU before any timing,
and so is the output of every timed block. A failed check stops the run.

Its second version adds the candidate A, the switch that follows the width, and
the sweep widths that switch needs. Their predictions sit in the section A switch
that follows the width of the same note, written before the run that measures them.

Its third version lifts the switch for narrow rows, so a lane of the lone warp may
walk up to 4 items in the maximum and the weights, and adds sweep rows at widths
2 and 4 and at lengths between the powers of two around every switch. Their
predictions sit in the section A switch for narrow rows, written before the run.
Every reading of the card now carries the memory in use beside the utilization,
and the record names whether the card was idle or shared with a working desktop.
"""
import argparse
import ctypes
import gc
from hashlib import sha256
from importlib.metadata import distribution
import json
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import zipfile

import torch

import ragged_pool_cuda as package
from ragged_pool_cuda._validation import check_metadata


SEED = 72001
EXISTING, ADAPTIVE = 0, 1
DEFAULT_SWITCH, WARP_EVERYWHERE, BLOCK_EVERYWHERE = 32, 4096, 0
FULL = {"warmup": 20, "rounds": 5, "samples": 50}
SMOKE = {"warmup": 2, "rounds": 2, "samples": 5}
BAND = 0.10
TOLERANCES = {
    "float32": {"rtol": 2e-4, "atol": 2e-6},
    "float64": {"rtol": 2e-10, "atol": 2e-12},
}

# The CPU study's eight cases, in its order, so they draw the same values and logits.
CPU_CASES = (
    ("empty_batch", [], 8, "float32"),
    ("empty_groups", [0, 0, 0, 0], 8, "float64"),
    ("singletons", [1] * 128, 8, "float32"),
    ("many_short", [4] * 128, 16, "float32"),
    ("balanced", [32] * 32, 32, "float32"),
    ("skewed", [0] + [1] * 14 + [1000], 32, "float32"),
    ("one_long", [4096], 16, "float64"),
    ("wide", [64] * 8, 128, "float64"),
)
# data_sha256 of each case under receipts/operator_timing/cases in docs/results/cpu-study.json.
CPU_STUDY_DATA_SHA256 = {
    "empty_batch": "d8dfcf9f929e439e025ca8d62576f713008f9a9fcf548b522964bacfe9b851ba",
    "empty_groups": "ef7fb6c0e88ec1c81f74b018a7be8462ae83908c6574a8a1d53710a21b360256",
    "singletons": "17fd4ff15dcf5785ea37fa82ddde4ef04c01b07b0129b35819279ce744ef849e",
    "many_short": "1bbcfd5275b85606b68734082ed428ec2ba149fc03f55f2ee5f8ee6a4db23db2",
    "balanced": "62943104666b82e7c65df3cb307985202b1442a051f7d45b16cd009a22b97582",
    "skewed": "7f5bf84e361c4c9df7b52c3d16b93f2a4f5a2698bdce30dbcba850c23fb1888d",
    "one_long": "6adc27ccc331d58fe8ce27504ca14032183621fcd743ddf5584592d0379a60cf",
    "wide": "022b847d6eee2924524c746b5289480f466145eb95eab19e2fa083ab74d017e1",
}
BOUND_CASES = (
    ("full_batch_float32", [32] * 128, 128, "float32"),
    ("full_batch_float64", [32] * 128, 128, "float64"),
    ("one_full_group", [4096], 128, "float64"),
    ("narrowest_full_batch", [32] * 128, 1, "float32"),
    ("skewed_full_batch", [1] * 127 + [3969], 128, "float32"),
    ("widest_singletons", [1] * 128, 128, "float32"),
)
SWEEP_LENGTHS = (8, 16, 32, 64, 128, 256)
SWEEP_CASES = tuple(
    (f"sweep_l{length}_d{width}", [length] * min(128, 4096 // length), width, "float32")
    for length in SWEEP_LENGTHS for width in (8, 128)
)
# The widths the switch rule added. They are drawn after every case above, so the
# cases above keep the values and logits the first record timed.
WIDTH_SWEEP_CASES = tuple(
    (f"sweep_l{length}_d{width}", [length] * min(128, 4096 // length), width, "float32")
    for length in SWEEP_LENGTHS for width in (1, 16, 32, 64)
)
# The rows the narrow switch added, drawn after every case above for the same reason:
# widths 2 and 4 at the six lengths, then for every sweep width the lengths between
# the powers of two around its switch S, at 3S/4, S + 1, 5S/4, 3S/2 and 7S/4.
NARROW_SWEEP_WIDTHS = (1, 2, 4, 8, 16, 32, 64, 128)

# The Predictions section of FORWARD_KERNEL.md at 95b00b8, written before any timing.
# "<" means the left median is more than 10 percent below the right one.
# "~" stands for the note's approximately equal sign: the two medians are within
# 10 percent of the smaller one. None means no kernel runs, so nothing is predicted.
PREDICTIONS = {
    "empty_batch": (None, "E ~ N < C"),
    "empty_groups": ("N ~ E", "E ~ N < C"),
    "singletons": ("N ~ E", "E ~ N < C"),
    "many_short": ("N < E", "N ~ E < C"),
    "balanced": ("N < E", "C < N < E"),
    "skewed": ("N < E", "C < N < E"),
    "one_long": ("N < E", "C < N < E"),
    "wide": ("N < E", "C < N < E"),
    "full_batch_float32": ("N < E", "C < N ~ E"),
    "full_batch_float64": ("N < E", "C < N ~ E"),
    "one_full_group": ("N < E", "C < N < E"),
    "narrowest_full_batch": ("N < E", "N < E < C"),
    "skewed_full_batch": ("N < E", "C < N < E"),
    "widest_singletons": ("N < E", "N ~ E ~ C"),
}
SWEEP_PREDICTIONS = {
    "sweep_l8_d8": "W ~ K", "sweep_l8_d128": "W < K",
    "sweep_l16_d8": "W ~ K", "sweep_l16_d128": "W ~ K",
    "sweep_l32_d8": "W ~ K", "sweep_l32_d128": "W ~ K",
    "sweep_l64_d8": "W ~ K", "sweep_l64_d128": "K < W",
    "sweep_l128_d8": "K < W", "sweep_l128_d128": "K < W",
    "sweep_l256_d8": "K < W", "sweep_l256_d128": "K < W",
}
# The section A switch that follows the width in FORWARD_KERNEL.md, written before
# the run that measures it. The rule's own check on every sweep row is judged in
# rule_check, not here.
SWITCH_PREDICTIONS = {
    "empty_batch": None,
    "empty_groups": "A ~ N", "singletons": "A ~ N", "many_short": "A ~ N",
    "balanced": "A < N", "skewed": "A ~ N", "one_long": "A ~ N", "wide": "A ~ N",
    "full_batch_float32": "A < N", "full_batch_float64": "A < N", "one_full_group": "A ~ N",
    "narrowest_full_batch": "A ~ N", "skewed_full_batch": "A ~ N", "widest_singletons": "A ~ N",
}
NATIVE = {
    "E": (EXISTING, DEFAULT_SWITCH),
    "N": (ADAPTIVE, DEFAULT_SWITCH),
    "W": (ADAPTIVE, WARP_EVERYWHERE),
    "K": (ADAPTIVE, BLOCK_EVERYWHERE),
}


def row_lanes(width):
    lanes = 1
    while lanes < 32 and lanes < width:
        lanes *= 2
    return lanes


def switch_for_width(width):
    """The switch pool uses with adaptive, written out the way pool.cu computes it.

    A lone warp runs 32 / row_lanes(width) item slots side by side, so each lane
    walks ceil(L * row_lanes(width) / 32) rows, and ceil(L / 32) items in the
    maximum and the weights. The warp path keeps a group while that is at most
    8 rows and at most 4 items. The suite's
    test_public_pool_takes_the_path_the_width_rule_names checks pool against it.
    """
    return min(4 * 32, 8 * (32 // row_lanes(width)))


def previous_switch_for_width(width):
    """The switch of the second version, min(32, 8 * (32 / row_lanes(D))), kept to compare the two rules."""
    return min(32, 8 * (32 // row_lanes(width)))


def between_lengths(width):
    """The lengths the third version adds around the switch of this width."""
    switch = switch_for_width(width)
    return (3 * switch // 4, switch + 1, 5 * switch // 4, 3 * switch // 2, 7 * switch // 4)


NARROW_SWEEP_CASES = tuple(
    (f"sweep_l{length}_d{width}", [length] * min(128, 4096 // length), width, "float32")
    for length in SWEEP_LENGTHS for width in (2, 4)
) + tuple(
    (f"sweep_l{length}_d{width}", [length] * min(128, 4096 // length), width, "float32")
    for width in NARROW_SWEEP_WIDTHS for length in between_lengths(width)
)


def launch_arguments(name, width):
    """A is the adaptive kernel with the switch pool now uses for this width."""
    return (ADAPTIVE, switch_for_width(width)) if name == "A" else NATIVE[name]


def tensor_bytes(tensor):
    """The bytes numpy's tobytes gives for a contiguous CPU tensor, without numpy."""
    tensor = tensor.detach().contiguous()
    if tensor.numel() == 0:
        return b""
    return ctypes.string_at(tensor.data_ptr(), tensor.numel() * tensor.element_size())


def digest_tensors(*tensors):
    """The digest examples/cpu_cost.py records for each case."""
    digest = sha256()
    for tensor in tensors:
        digest.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
        digest.update(tensor_bytes(tensor))
    return digest.hexdigest()


def make_cases(definitions, device):
    """Draw every case from one generator in a fixed order, then copy it to the card once."""
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    cases = []
    for group, entries in definitions:
        for name, lengths, width, dtype_name in entries:
            dtype = getattr(torch, dtype_name)
            offsets = torch.tensor([0] + lengths, dtype=torch.int64).cumsum(0)
            values = torch.randn(sum(lengths), width, dtype=dtype, generator=generator).clamp_(-6, 6)
            logits = torch.randn(sum(lengths), dtype=dtype, generator=generator).clamp_(-6, 6)
            # The CPU study also draws an upstream gradient. Drawing it keeps the
            # generator in step with that study. Nothing here uses it.
            upstream = torch.randn(len(lengths), width, dtype=dtype, generator=generator)
            cases.append({
                "name": name, "group": group, "lengths": lengths, "width": width, "dtype": dtype_name,
                "data_sha256": digest_tensors(values, logits, offsets, upstream),
                "cpu": (values, logits, offsets),
                "cuda": tuple(item.to(device) for item in (values, logits, offsets)),
            })
    return cases


def oracle(values, logits, offsets):
    """Float64 softmax and weighted sums on the CPU, one group at a time."""
    values64, logits64 = values.to(torch.float64), logits.to(torch.float64)
    boundaries = offsets.tolist()
    rows = []
    for start, stop in zip(boundaries, boundaries[1:]):
        if start == stop:
            rows.append(torch.zeros(values64.shape[1], dtype=torch.float64))
        else:
            weights = torch.softmax(logits64[start:stop], dim=0)
            rows.append((weights[:, None] * values64[start:stop]).sum(dim=0))
    return torch.stack(rows) if rows else torch.zeros(0, values64.shape[1], dtype=torch.float64)


def native(name):
    # _forward_study runs the admission this process chose. Every record of this study used the
    # single thread check, the default then, so a run that should match them sets
    # RAGGED_POOL_CUDA_ADMISSION=serial.
    def call(values, logits, offsets):
        kernel, switch_length = launch_arguments(name, values.shape[1])
        return torch.ops.ragged_pool_cuda._forward_study.default(values, logits, offsets, kernel, switch_length, 0)[0]
    return call


def composition_known_valid(values, logits, offsets):
    """The segmented stable softmax of examples/pool_baselines.py, for admitted inputs."""
    groups = offsets.shape[0] - 1
    if values.shape[0] == 0:
        zero = values.sum(dim=0) * 0 + logits.sum() * 0
        return zero.unsqueeze(0).expand(groups, values.shape[1]).clone()
    lengths = offsets[1:] - offsets[:-1]
    indices = torch.repeat_interleave(
        torch.arange(groups, device=offsets.device), lengths, output_size=values.shape[0])
    maxima = torch.segment_reduce(logits.detach(), "max", offsets=offsets)
    unnormalized = (logits - maxima[indices]).exp()
    totals = torch.segment_reduce(unnormalized, "sum", offsets=offsets)
    weights = unnormalized / totals[indices]
    return torch.segment_reduce(values * weights[:, None], "sum", offsets=offsets)


def composition(values, logits, offsets):
    """Check the native admission contract with tensor operations and one host read, then pool."""
    check_metadata(values, logits, offsets)
    count = values.shape[0]
    invalid = (offsets[0] != 0) | (offsets[-1] != count) | (offsets < 0).any() | (offsets > count).any()
    invalid = invalid | (offsets[1:] < offsets[:-1]).any()
    for tensor in (values, logits):
        invalid = invalid | ~torch.isfinite(tensor).all() | (tensor.abs() > 1000).any()
    if invalid.item():
        raise RuntimeError("offsets, values or logits fail the native admission contract")
    return composition_known_valid(values, logits, offsets)


COMPLETE = {"E": native("E"), "N": native("N"), "C": composition}


def ulp_distance(first, second):
    """The largest difference in units of the last place of the larger magnitude."""
    if first.numel() == 0:
        return 0.0
    finfo = torch.finfo(first.dtype)
    a, b = first.cpu().to(torch.float64), second.cpu().to(torch.float64)
    _, exponent = torch.frexp(torch.maximum(a.abs(), b.abs()))
    spacing = torch.clamp(finfo.eps * torch.pow(2.0, (exponent - 1).to(torch.float64)),
                          min=finfo.smallest_normal * finfo.eps)
    return float(((a - b).abs() / spacing).max())


def same_bytes(first, second):
    integer = torch.int32 if first.dtype == torch.float32 else torch.int64
    return first.shape == second.shape and torch.equal(first.contiguous().view(integer), second.contiguous().view(integer))


def largest_difference(first, second):
    return float((first.cpu().to(torch.float64) - second.cpu().to(torch.float64)).abs().max()) if first.numel() else 0.0


def oracle_check(case, name, actual, expected):
    """Stop the run when an output leaves the documented tolerance of float64 math."""
    values = case["cuda"][0]
    if actual.dtype != values.dtype or actual.device != values.device:
        raise AssertionError(f"{case['name']} {name} returned the wrong dtype or device")
    torch.testing.assert_close(actual.cpu(), expected.to(values.dtype), **TOLERANCES[case["dtype"]],
                               msg=lambda text: f"{case['name']} {name}: {text}")


def check_case(case):
    """Compare every candidate with float64 math. Return the record and the reference outputs."""
    values, logits, offsets = case["cuda"]
    expected = oracle(*case["cpu"])
    names = ("W", "K") if case["group"] == "sweep" else ("E", "N", "A", "C")
    outputs, record = {}, {}
    for name in names:
        actual = (COMPLETE.get(name) or native(name))(values, logits, offsets)
        torch.cuda.synchronize()
        oracle_check(case, name, actual, expected)
        outputs[name] = actual
        record[f"{name}_largest_difference_from_float64"] = largest_difference(actual, expected)
    adaptive = "W" if case["group"] == "sweep" else "N"
    # A different result here is a missed prediction, not a stop, as long as it stays in tolerance.
    again = native(adaptive)(values, logits, offsets)
    oracle_check(case, adaptive, again, expected)
    record[f"{adaptive}_repeat_identical_bytes"] = same_bytes(outputs[adaptive], again)
    if "E" in outputs:
        record["E_N_largest_difference"] = largest_difference(outputs["E"], outputs["N"])
        record["E_N_largest_ulps"] = ulp_distance(outputs["E"], outputs["N"])
        record["E_N_identical_bytes"] = same_bytes(outputs["E"], outputs["N"])
        record["N_A_largest_difference"] = largest_difference(outputs["N"], outputs["A"])
        record["N_A_identical_bytes"] = same_bytes(outputs["N"], outputs["A"])
    return record, outputs, expected


def quantile(ordered, fraction):
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def series_record(microseconds):
    """Round to a tenth of a microsecond first, so the summary can be recomputed from the record."""
    stored = [round(item, 1) for item in microseconds]
    ordered = sorted(stored)
    return {"summary": {"count": len(ordered), "median_us": statistics.median(ordered),
                        "p5_us": quantile(ordered, 0.05), "p95_us": quantile(ordered, 0.95)},
            "samples_us": stored}


def rotated(names, round_index):
    shift = round_index % len(names)
    return names[shift:] + names[:shift]


class Quiet:
    """Inference mode and no garbage collection while timing, as the CPU study's timer had."""

    def __enter__(self):
        self.mode = torch.inference_mode()
        self.mode.__enter__()
        self.collecting = gc.isenabled()
        gc.disable()

    def __exit__(self, *exception):
        if self.collecting:
            gc.enable()
        return self.mode.__exit__(*exception)


def timed_output_matches(case, name, output, reference, expected):
    """True when a timed output has the reference bytes. Outside tolerance stops the run."""
    if same_bytes(output, reference):
        return True
    oracle_check(case, name, output, expected)
    return False


def time_complete(case, names, plan, references, expected):
    """Synchronize, read the clock, make one call, synchronize, read the clock."""
    values, logits, offsets = case["cuda"]
    samples = {name: [] for name in names}
    identical = {name: True for name in names}
    with Quiet():
        for name in names:
            for _ in range(plan["warmup"]):
                COMPLETE[name](values, logits, offsets)
        torch.cuda.synchronize()
        for round_index in range(plan["rounds"]):
            for name in rotated(list(names), round_index):
                call = COMPLETE[name]
                output = None
                for _ in range(plan["samples"]):
                    # Free the last output before the clock starts, not inside the timed call.
                    output = None
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    output = call(values, logits, offsets)
                    torch.cuda.synchronize()
                    samples[name].append((time.perf_counter_ns() - start) / 1000.0)
                identical[name] &= timed_output_matches(case, name, output, references[name], expected)
                del output
    return {name: {**series_record(series), "last_output_of_each_round_identical_bytes": identical[name]}
            for name, series in samples.items()}


def time_kernel(case, names, plan, references, expected):
    """Event pairs inside _forward_study, one block of launches per candidate and round."""
    values, logits, offsets = case["cuda"]
    samples = {name: [] for name in names}
    blocks = {name: [] for name in names}
    identical = {name: True for name in names}
    with Quiet():
        for name in names:
            kernel, switch_length = launch_arguments(name, values.shape[1])
            torch.ops.ragged_pool_cuda._forward_study.default(values, logits, offsets, kernel, switch_length, plan["warmup"])
        for round_index in range(plan["rounds"]):
            for name in rotated(list(names), round_index):
                kernel, switch_length = launch_arguments(name, values.shape[1])
                output, timing = torch.ops.ragged_pool_cuda._forward_study.default(
                    values, logits, offsets, kernel, switch_length, plan["samples"])
                pairs = [item * 1000.0 for item in timing[:-1].tolist()]
                samples[name].extend(pairs)
                blocks[name].append({"span_us": round(float(timing[-1]) * 1000.0, 3),
                                     "sum_of_pairs_us": round(sum(pairs), 3)})
                identical[name] &= timed_output_matches(case, name, output, references[name], expected)
    result = {name: {**series_record(series), "blocks": blocks[name],
                     "output_of_each_block_identical_bytes": identical[name]}
              for name, series in samples.items()}
    if not case["lengths"]:
        for entry in result.values():
            entry["note"] = "No kernel launches for an empty batch. The event pairs enclose no work."
    return result


def judge(chain, medians):
    """Score every pair a chain such as "C < N ~ E" implies.

    Each name in the chain is compared with every name to its right. The pair
    must satisfy "<" when any link between them is "<", and "~" when every
    link between them is "~". So "C < N ~ E" needs C below N and below E, and
    N ~ E ~ C needs all three within 10 percent of each other.

    Every stored sample is a multiple of 0.1 microseconds, so every median is
    a multiple of 0.05. The comparison runs on whole twentieths of a
    microsecond, so a pair exactly 10 percent apart is judged the way the
    note defines it and not by the rounding of a float product.
    """
    tokens = chain.split()
    names, links = tokens[0::2], tokens[1::2]
    if any(link not in ("<", "~") for link in links):
        raise ValueError(f"unknown relation in {chain}")
    relations = []
    for i, left in enumerate(names):
        for j in range(i + 1, len(names)):
            right = names[j]
            relation = "<" if "<" in links[i:j] else "~"
            a, b = medians[left], medians[right]
            x, y = round(a * 20), round(b * 20)
            # BAND is 0.10, so "more than 10 percent below" is 10x < 9y and
            # "within 10 percent of the smaller" is 10|x-y| <= min(x,y).
            held = 10 * x < 9 * y if relation == "<" else 10 * abs(x - y) <= min(x, y)
            relations.append({"relation": f"{left} {relation} {right}",
                              "ratio": a / b if b else None, "held": held})
    return {"predicted": chain, "relations": relations, "held": all(item["held"] for item in relations)}


def rule_check(case, medians):
    """The switch item's check on one sweep row: the path the switch rule picks is no slower.

    No slower means the chosen median is at most the other median, judged in whole
    twentieths of a microsecond like judge, so a tie holds.
    """
    length, width = case["lengths"][0], case["width"]
    switch = switch_for_width(width)
    chosen, other = ("W", "K") if length <= switch else ("K", "W")
    held = round(medians[chosen] * 20) <= round(medians[other] * 20)
    # The second version's rule on the same row, recorded beside it and not judged.
    previous = previous_switch_for_width(width)
    previous_chosen, previous_other = ("W", "K") if length <= previous else ("K", "W")
    return {"predicted": "the path the switch rule picks is no slower than the other path",
            "switch_length": switch, "chosen": chosen, "chosen_median_us": medians[chosen],
            "other_median_us": medians[other], "held": held,
            "previous_switch_length": previous, "previous_chosen": previous_chosen,
            "previous_would_hold": round(medians[previous_chosen] * 20) <= round(medians[previous_other] * 20)}


def numeric_predictions(entries):
    """The three predictions about the numbers in the Predictions section of FORWARD_KERNEL.md."""
    timed = [entry for entry in entries if entry["group"] != "sweep"]
    # Every N output counts: the repeated launch in the check and every timed block and round.
    repeats = all(entry["correctness"]["N_repeat_identical_bytes"]
                  and entry["kernel_only"]["N"]["output_of_each_block_identical_bytes"]
                  and entry["complete_call"]["N"]["last_output_of_each_round_identical_bytes"]
                  for entry in timed)
    float32 = max((entry["correctness"]["E_N_largest_ulps"] for entry in timed if entry["dtype"] == "float32"), default=0.0)
    float64 = max((entry["correctness"]["E_N_largest_difference"] for entry in timed if entry["dtype"] == "float64"), default=0.0)
    return [
        {"predicted": "Two runs of N on the same inputs give identical bytes", "measured": repeats, "held": repeats},
        {"predicted": "The largest E and N difference in float32 is at most one unit in the last place",
         "measured_ulps": float32, "held": float32 <= 1.0},
        {"predicted": "The largest E and N difference in float64 stays below 1e-13",
         "measured": float64, "held": float64 < 1e-13},
    ]


def nvidia_smi(fields):
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return "unavailable: nvidia-smi is not on PATH"
    try:
        completed = subprocess.run([executable, f"--query-gpu={fields}", "--format=csv,noheader"],
                                   capture_output=True, text=True, check=False, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"unavailable: {type(error).__name__}"
    lines = completed.stdout.strip().splitlines()
    if completed.returncode != 0 or not lines:
        return f"unavailable: nvidia-smi exited {completed.returncode} with {len(lines)} lines"
    return lines[0]


DEVICE_STATE = "clocks.sm,clocks.mem,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,pstate"
IDLE_LIMIT = 30


def utilization_readings():
    """Read the card's utilization and memory five times, one second apart, before any timing."""
    readings, lines = [], []
    for _ in range(5):
        text = nvidia_smi("utilization.gpu,memory.used,memory.total")
        match = re.match(r"(\d+)", text)
        if match is None:
            raise SystemExit(f"nvidia-smi gave no utilization, so the card's load cannot be shown: {text}")
        readings.append(int(match.group(1)))
        lines.append(text)
        time.sleep(1.0)
    return readings, lines


def conditions(busy_limit):
    """Name the load the run allowed. Above the idle limit the card was shared on purpose."""
    if busy_limit <= IDLE_LIMIT:
        return f"idle card: every utilization reading before the start at most {busy_limit} percent"
    return (f"working desktop: timed beside the ordinary work of a desktop in use, accepting up to {busy_limit} "
            "percent utilization before the start, with utilization and memory recorded before the start and "
            "before and after every case")


def declared_environment(properties):
    """The limits in the record name this environment, so a run anywhere else stops."""
    found = (sys.platform, torch.__version__, torch.version.cuda, torch.cuda.device_count(),
             (properties.major, properties.minor), properties.name)
    if (sys.platform != "win32" or str(torch.__version__) != "2.9.1+cu128" or torch.version.cuda != "12.8"
            or torch.cuda.device_count() != 1 or (properties.major, properties.minor) != (8, 9)
            or "RTX 4090" not in properties.name):
        raise AssertionError(f"The study's limits describe one RTX 4090 on Windows with torch 2.9.1+cu128, not {found}")


def installed_identity(script, wheel):
    installed = distribution("ragged-pool-cuda")
    direct = installed.read_text("direct_url.json")
    prefix = Path(sys.prefix).resolve()
    imported = Path(package.__file__).resolve(strict=True)
    if direct and json.loads(direct).get("dir_info", {}).get("editable"):
        raise AssertionError("Use an ordinary installed CUDA wheel")
    if (imported != Path(installed.locate_file("ragged_pool_cuda/__init__.py")).resolve(strict=True)
            or not imported.is_relative_to(prefix) or installed.version != package.__version__):
        raise AssertionError("The CUDA import must match this environment's distribution")
    libraries = list(imported.parent.glob("_C*.pyd")) + list(imported.parent.glob("_C*.so"))
    recorded = {Path(installed.locate_file(path)).resolve() for path in installed.files or ()}
    loaded = {Path(path).resolve() for path in torch.ops.loaded_libraries}
    if len(libraries) != 1 or libraries[0].resolve() not in recorded or libraries[0].resolve() not in loaded:
        raise AssertionError("Expected one recorded and loaded installed CUDA native library")
    library_sha256 = sha256(libraries[0].read_bytes()).hexdigest()
    with zipfile.ZipFile(wheel) as archive:
        members = [name for name in archive.namelist() if name.startswith("ragged_pool_cuda/") and not name.endswith("/")]
        if sum(1 for name in members if re.fullmatch(r"ragged_pool_cuda/_C[^/]*\.(pyd|so)", name)) != 1:
            raise AssertionError("The --wheel file must hold exactly one native library")
        # Every package file the study runs, the native library and _validation.py among them.
        for name in members:
            installed_file = Path(installed.locate_file(name))
            if not installed_file.is_file() or installed_file.read_bytes() != archive.read(name):
                raise AssertionError(f"The installed {name} differs from the --wheel file")
    if any((parent / "pyproject.toml").is_file() for parent in script.parents):
        raise AssertionError("Copy the study outside every source checkout")
    # Local paths stay out of the record. The checks above ran against them.
    return {"installed_wheel_not_editable": True, "import_matches_distribution": True,
            "native_library_recorded_and_loaded": True, "installed_package_files_match_wheel": True,
            "package_version": package.__version__, "native_library": libraries[0].name,
            "native_library_sha256": library_sha256,
            "script_sha256": sha256(script.read_bytes()).hexdigest()}


def run(arguments):
    started = time.perf_counter()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    plan = SMOKE if arguments.smoke else FULL
    script = Path(__file__).resolve()
    identity = installed_identity(script, arguments.wheel)
    if not torch.cuda.is_available():
        raise AssertionError("An unavailable CUDA device is not a skipped pass")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    properties = torch.cuda.get_device_properties(device)
    declared_environment(properties)
    readings, reading_lines = utilization_readings()
    if max(readings) > arguments.busy_limit:
        raise SystemExit(f"The card is busy: utilization readings {readings} reach above {arguments.busy_limit} percent")
    record = {
        "schema": "ragged-pool-cuda forward kernel study 3",
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "date_timezone": "UTC",
        "description": "Kernel only and complete call times of the existing and adaptive forward kernels and the "
                       "eager composition on one card. One machine, one driver, one toolkit, bounded sizes. "
                       "No general speed claim.",
        "limits": "One RTX 4090 with unlocked clocks in one Windows machine, torch 2.9.1 with its CUDA 12.8 runtime "
                  "and the sizes N<=4096, 1<=D<=128 and 0<=B<=128. This script checks the card, the platform and "
                  "torch. The toolkit that compiled the wheel is named by the build log, not checked here. Backward "
                  "kernels are unchanged and untimed. Times are from event pairs and from the host clock as the "
                  "protocol in FORWARD_KERNEL.md describes.",
        "smoke": bool(arguments.smoke),
        "source_revision": arguments.source_revision,
        "wheel": {"name": arguments.wheel.name, "sha256": sha256(arguments.wheel.read_bytes()).hexdigest()},
        "identity": identity,
        "environment": {
            "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda, "device_count": torch.cuda.device_count(),
            "device_name": properties.name, "capability": f"{properties.major}.{properties.minor}",
            "sm_count": properties.multi_processor_count, "total_memory_bytes": properties.total_memory,
            "driver": nvidia_smi("name,driver_version"),
            "utilization_before_start_percent": readings, "busy_limit_percent": arguments.busy_limit,
            "device_before_start": reading_lines, "device_state_fields": DEVICE_STATE,
            "conditions": conditions(arguments.busy_limit),
            "nsight_compute": ("available, but this script runs no profile" if shutil.which("ncu")
                               else "unavailable: ncu is not on PATH"),
        },
        "protocol": {
            "seed": SEED, "draw": "values, logits and upstream for every case with randn and clamp to [-6,6] "
                                  "where the study clamps, in the order cpu study, bound, sweep. upstream is unused.",
            **plan, "band": BAND, "tolerances": TOLERANCES, "default_switch": DEFAULT_SWITCH,
            "complete_call": "torch.cuda.synchronize, perf_counter_ns, one call, torch.cuda.synchronize, perf_counter_ns",
            "kernel_only": "CUDA event pairs inside _forward_study behind a stream hold, one block per candidate and round",
            "while_timing": "torch.inference_mode, garbage collection off, one intraop and one interop thread",
            "candidates": {"E": "kernel 0, switch 32", "N": "kernel 1, switch 32", "C": "eager composition",
                           "W": "kernel 1, switch 4096", "K": "kernel 1, switch 0",
                           "A": "kernel 1, switch from the width rule pool uses with adaptive"},
            "switch_rule": {"rule": "min(128, 8 * (32 / row_lanes(D))), so a lane of the lone warp walks at most "
                                    "8 rows and at most 4 items in the maximum and the weights",
                            "switch_by_width": {str(width): switch_for_width(width)
                                                for width in (1, 2, 3, 4, 5, 8, 9, 16, 17, 128)},
                            "previous_rule": "min(32, 8 * (32 / row_lanes(D))), recorded on sweep rows and not judged"},
            "relations": {"<": "left median more than 10 percent below the right",
                          "~": "medians within 10 percent of the smaller",
                          "chains": "every pair a chain implies is judged, see judge in the script"},
        },
        "cases": [],
    }
    cases = make_cases((("cpu study", CPU_CASES), ("bound", BOUND_CASES), ("sweep", SWEEP_CASES),
                        ("sweep", WIDTH_SWEEP_CASES), ("sweep", NARROW_SWEEP_CASES)), device)
    for case in cases:
        if case["group"] == "cpu study" and case["data_sha256"] != CPU_STUDY_DATA_SHA256[case["name"]]:
            raise AssertionError(f"{case['name']} does not draw the CPU study's data")
    # Correctness first, for every case, before any timing.
    with Quiet():
        checks = {case["name"]: check_case(case) for case in cases}
    for case in cases:
        correctness, references, expected = checks[case["name"]]
        entry = {"name": case["name"], "group": case["group"], "B": len(case["lengths"]),
                 "N": sum(case["lengths"]), "D": case["width"], "dtype": case["dtype"],
                 "longest_group": max(case["lengths"], default=0), "lengths": case["lengths"],
                 "data_sha256": case["data_sha256"], "correctness": correctness}
        if case["group"] == "cpu study":
            entry["matches_cpu_study_data"] = True
        entry["device_before"] = nvidia_smi(DEVICE_STATE)
        if case["group"] == "sweep":
            kernel = time_kernel(case, ["W", "K"], plan, references, expected)
            medians = {n: s["summary"]["median_us"] for n, s in kernel.items()}
            entry["kernel_only"] = kernel
            # The rows the second and third versions added have no prediction from 95b00b8.
            chain = SWEEP_PREDICTIONS.get(case["name"])
            entry["prediction"] = {"kernel_only": None if chain is None else judge(chain, medians)}
            entry["switch_prediction"] = {"rule": rule_check(case, medians)}
        else:
            kernel = time_kernel(case, ["E", "N", "A"], plan, references, expected)
            complete = time_complete(case, ["E", "N", "C"], plan, references, expected)
            entry["kernel_only"], entry["complete_call"] = kernel, complete
            medians = {n: s["summary"]["median_us"] for n, s in kernel.items()}
            kernel_chain, complete_chain = PREDICTIONS[case["name"]]
            entry["prediction"] = {
                "kernel_only": None if kernel_chain is None else judge(kernel_chain, medians),
                "complete_call": judge(complete_chain, {n: s["summary"]["median_us"] for n, s in complete.items()}),
            }
            switch_chain = SWITCH_PREDICTIONS[case["name"]]
            entry["switch_prediction"] = {"kernel_only": None if switch_chain is None else judge(switch_chain, medians)}
        entry["device_after"] = nvidia_smi(DEVICE_STATE)
        # The card's copies of the inputs must still be the drawn data.
        entry["inputs_unchanged_after_timing"] = all(
            torch.equal(on_card.cpu(), drawn) for on_card, drawn in zip(case["cuda"], case["cpu"]))
        if not entry["inputs_unchanged_after_timing"]:
            raise AssertionError(f"{case['name']} inputs changed on the card during timing")
        record["cases"].append(entry)
    record["numeric_predictions"] = numeric_predictions(record["cases"])
    judged = [p for case in record["cases"] for p in case["prediction"].values() if p is not None]
    judged += record["numeric_predictions"]
    record["predictions_held"] = sum(p["held"] for p in judged)
    record["predictions_total"] = len(judged)
    switched = [p for case in record["cases"] for p in case["switch_prediction"].values() if p is not None]
    record["switch_predictions_held"] = sum(p["held"] for p in switched)
    record["switch_predictions_total"] = len(switched)
    record["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    return record


def main():
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON record path")
    parser.add_argument("--source-revision", required=True, help="Commit the wheel was built from")
    parser.add_argument("--wheel", type=Path, required=True, help="The installed wheel file, checked against the library")
    parser.add_argument("--smoke", action="store_true", help="Few samples, to check the script, not a study record")
    parser.add_argument("--busy-limit", type=int, default=IDLE_LIMIT,
                        help="Refuse to time when any of five utilization readings exceeds this percent")
    arguments = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", arguments.source_revision):
        parser.error("The source revision must be a complete lowercase SHA1 identifier")
    if arguments.output.exists() or arguments.output.is_symlink():
        parser.error("The output record must be new")
    if not arguments.wheel.is_file():
        parser.error("The wheel must be an existing file")
    if not 0 <= arguments.busy_limit < 100:
        parser.error("The busy limit must be a percent from 0 to 99")
    record = run(arguments)
    text = json.dumps(record, indent=1, allow_nan=False) + "\n"
    # Each list of numbers goes on one line, so the samples do not take one line each.
    # Only a list that json.dumps opened with a line break matches, never text inside a string.
    text = re.sub(r"\[\n\s*(-?[0-9][0-9.eE+-]*(?:,\n\s*-?[0-9][0-9.eE+-]*)*)\n\s*\]",
                  lambda match: "[" + ", ".join(part.strip() for part in match.group(1).split(",")) + "]", text)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("x", encoding="utf-8") as stream:
        stream.write(text)
    print(f"STUDY {'SMOKE ' if arguments.smoke else ''}PASSED, {len(record['cases'])} cases, "
          f"{record['predictions_held']} of {record['predictions_total']} predictions held, "
          f"{record['switch_predictions_held']} of {record['switch_predictions_total']} switch predictions held, "
          f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
