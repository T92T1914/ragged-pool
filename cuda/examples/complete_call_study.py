"""Time the complete call and the forward plus backward step on the old route, the new route and the composition.

COMPLETE_CALL.md fixed the protocol, the routes and the predictions before this
script existed. It measures one card in one machine with one driver, one toolkit
and the bounded sizes of the companion, and it makes no general speed claim.

O is the old route, the single thread check with the existing kernels. P is the
new route, the parallel check with the adaptive kernels. C is the eager
composition of the forward study. Every route's output and gradients are
checked against float64 math on the CPU before any timing, and so are the
results of every timed block. A failed check stops the run.

The draws, the composition and the judging of a prediction chain come from
forward_study.py beside this file, so the fourteen shapes get the values and
logits the forward study timed, and the upstream gradient it drew and left unused.
"""
import argparse
import ctypes
import gc
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
import re
import shutil
import sys
import tempfile
import time

import torch
from torch.profiler import ProfilerActivity, profile, record_function


def load_forward_study():
    """Load forward_study.py from this directory. Python -I leaves the directory off sys.path."""
    path = Path(__file__).resolve().with_name("forward_study.py")
    spec = importlib.util.spec_from_file_location("forward_study", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


FS, FORWARD_STUDY_PATH = load_forward_study()

SERIAL, PARALLEL = 0, 1
EXISTING, ADAPTIVE = 0, 1
FULL = {"warmup": 20, "rounds": 5, "samples": 50}
SMOKE = {"warmup": 2, "rounds": 2, "samples": 5}
ROUTES = ("O", "P", "C")
TIMELINE_CASE, TIMELINE_STEPS = "full_batch_float32", 3

# data_sha256 of the fourteen shapes in cuda/evidence/forward-kernel-study-windows-sm89-20261122.json.
FORWARD_STUDY_DATA_SHA256 = {
    **FS.CPU_STUDY_DATA_SHA256,
    "full_batch_float32": "bfa84a547dd75691eba86a8f4ef0a66c15d145c75c4192c2033f52ecb6835983",
    "full_batch_float64": "1a2a208b8ada2d8e8cb69bde5c8ce967366e5a323298e4539c6e99d6fc8ef998",
    "one_full_group": "6a13520476a2ccb944ee1df491a3b6f57ca02511fd15493399213e30fcc9dc38",
    "narrowest_full_batch": "d794b3f52078b27fbd07a1df3852af1efacd8670c7354585b1e473caa6fd9185",
    "skewed_full_batch": "c99bbd2812ffcadc4a7928cae599f070894d6dac6a7a4fd9b53630cb21576a54",
    "widest_singletons": "f64a89f79de85db27b7ec02d3c4f268b241473f979a7abd1850184712d2e6b86",
}

# The Predictions section of COMPLETE_CALL.md at 74e58f0, written before any timing.
# "~" stands for the note's approximately equal sign, as in forward_study.py.
# Each forward entry is the chain, then the admission share ranges of O and P in percent.
FORWARD_PREDICTIONS = {
    "empty_batch": ("P ~ O < C", (34, 65), (34, 65)),
    "empty_groups": ("P ~ O < C", (23, 54), (23, 54)),
    "singletons": ("P < O < C", (54, 85), (21, 52)),
    "many_short": ("P < O < C", (77, 100), (24, 55)),
    "balanced": ("P < C < O", (78, 100), (21, 52)),
    "skewed": ("P < C < O", (17, 48), (7, 29)),
    "one_long": ("P < C < O", (15, 46), (5, 22)),
    "wide": ("P < C < O", (66, 97), (21, 52)),
    "full_batch_float32": ("P < C < O", (82, 100), (25, 56)),
    "full_batch_float64": ("P < C < O", (82, 100), (28, 59)),
    "one_full_group": ("P < C < O", (28, 59), (3, 16)),
    "narrowest_full_batch": ("P < O < C", (75, 100), (24, 55)),
    "skewed_full_batch": ("P < C < O", (25, 56), (2, 12)),
    "widest_singletons": ("P < O ~ C", (80, 100), (25, 56)),
}
STEP_PREDICTIONS = {
    "empty_batch": "P ~ O < C",
    "empty_groups": "P ~ O < C",
    "singletons": "P < O < C",
    "many_short": "P < O ~ C",
    "balanced": "P < C < O",
    "skewed": "P < C < O",
    "one_long": "P < C < O",
    "wide": "P < C < O",
    "full_batch_float32": "P < C < O",
    "full_batch_float64": "P < C < O",
    "one_full_group": "P < C < O",
    "narrowest_full_batch": "P < O < C",
    "skewed_full_batch": "C < P < O",
    "widest_singletons": "P < C < O",
}
# An empty batch launches no backward kernel, so nothing is predicted there.
BACKWARD_KERNEL_PREDICTIONS = {
    name: None if name == "empty_batch" else ("B1 ~ B0" if name in ("empty_groups", "singletons") else "B1 < B0")
    for name in STEP_PREDICTIONS
}


def route_forward(admission, kernel):
    def call(values, logits, offsets):
        return torch.ops.ragged_pool_cuda._route_forward.default(values, logits, offsets, admission, kernel)
    return call


FORWARD = {"O": route_forward(SERIAL, EXISTING), "P": route_forward(PARALLEL, ADAPTIVE), "C": FS.composition}
ADMISSION = {"O": SERIAL, "P": PARALLEL}
BACKWARD_KERNEL = {"B0": EXISTING, "B1": ADAPTIVE}


class NativeRoute(torch.autograd.Function):
    """A native route through autograd: _route_forward forward and _route_backward backward.

    The public pool registers its formula with torch.library.register_autograd. This
    function pays for autograd the same way the composition does, which the record names.
    """

    @staticmethod
    def forward(ctx, values, logits, offsets, admission, kernel):
        ctx.save_for_backward(values, logits, offsets)
        ctx.choice = (admission, kernel)
        return torch.ops.ragged_pool_cuda._route_forward.default(values, logits, offsets, admission, kernel)

    @staticmethod
    def backward(ctx, upstream):
        values, logits, offsets = ctx.saved_tensors
        grad_values, grad_logits = torch.ops.ragged_pool_cuda._route_backward.default(
            upstream, values, logits, offsets, *ctx.choice)
        return grad_values, grad_logits, None, None, None


def native_step(admission, kernel):
    def step(values, logits, offsets, upstream):
        output = NativeRoute.apply(values, logits, offsets, admission, kernel)
        return torch.autograd.grad(output, (values, logits), upstream)
    return step


def composition_step(values, logits, offsets, upstream):
    output = FS.composition(values, logits, offsets)
    return torch.autograd.grad(output, (values, logits), upstream)


STEPS = {"O": native_step(SERIAL, EXISTING), "P": native_step(PARALLEL, ADAPTIVE), "C": composition_step}


def admission_study(values, logits, offsets, admission, repeats):
    return torch.ops.ragged_pool_cuda._admission_study.default(values, logits, offsets, None, admission, repeats)


def backward_study(case, kernel, repeats):
    values, logits, offsets, upstream = case["cuda"]
    return torch.ops.ragged_pool_cuda._backward_study.default(
        upstream, values, logits, offsets, kernel, FS.switch_for_width(case["width"]), repeats)


class Nvml:
    """The card's utilization and memory in use from NVML, through ctypes.

    The driver installs NVML. The acceptance environment holds no pynvml. NVML's
    utilization is the share of its own recent sampling period, not of one sample.
    """

    class Utilization(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    class Memory(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    def __init__(self):
        name = "nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1"
        try:
            self.library = ctypes.CDLL(name)
        except OSError as error:
            raise SystemExit(f"NVML is unavailable, so the card's load cannot be recorded: {type(error).__name__}")
        self.handle = ctypes.c_void_p()
        if self.library.nvmlInit_v2() != 0:
            raise SystemExit("nvmlInit_v2 failed, so the card's load cannot be recorded")
        self.library.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        self.library.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p, ctypes.POINTER(self.Utilization)]
        self.library.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(self.Memory)]
        if self.library.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.handle)) != 0:
            raise SystemExit("NVML found no device 0, so the card's load cannot be recorded")
        self.utilization, self.memory = self.Utilization(), self.Memory()

    def read(self):
        """[utilization percent, MiB in use], or None when NVML refused this one reading."""
        if (self.library.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(self.utilization)) != 0
                or self.library.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(self.memory)) != 0):
            return None
        return [self.utilization.gpu, self.memory.used // (1024 * 1024)]

    def close(self):
        self.library.nvmlShutdown()


class NoCollection:
    """Garbage collection off while timing, with autograd left on for the step."""

    def __enter__(self):
        self.collecting = gc.isenabled()
        gc.disable()

    def __exit__(self, *exception):
        if self.collecting:
            gc.enable()
        return False


def make_cases(device):
    """Draw the fourteen shapes as forward_study.make_cases draws them, and keep the upstream gradient."""
    generator = torch.Generator(device="cpu").manual_seed(FS.SEED)
    cases = []
    for group, entries in (("cpu study", FS.CPU_CASES), ("bound", FS.BOUND_CASES)):
        for name, lengths, width, dtype_name in entries:
            dtype = getattr(torch, dtype_name)
            offsets = torch.tensor([0] + lengths, dtype=torch.int64).cumsum(0)
            values = torch.randn(sum(lengths), width, dtype=dtype, generator=generator).clamp_(-6, 6)
            logits = torch.randn(sum(lengths), dtype=dtype, generator=generator).clamp_(-6, 6)
            upstream = torch.randn(len(lengths), width, dtype=dtype, generator=generator)
            drawn = (values, logits, offsets, upstream)
            cases.append({
                "name": name, "group": group, "lengths": lengths, "width": width, "dtype": dtype_name,
                "data_sha256": FS.digest_tensors(*drawn), "cpu": drawn,
                "cuda": tuple(item.to(device) for item in drawn),
            })
    return cases


def gradient_oracle(values, logits, offsets, upstream):
    """Float64 autograd of softmax and weighted sums on the CPU, one group at a time."""
    values64 = values.to(torch.float64).requires_grad_(True)
    logits64 = logits.to(torch.float64).requires_grad_(True)
    upstream64 = upstream.to(torch.float64)
    boundaries = offsets.tolist()
    total = torch.zeros((), dtype=torch.float64)
    for group, (start, stop) in enumerate(zip(boundaries, boundaries[1:])):
        if start != stop:
            weights = torch.softmax(logits64[start:stop], dim=0)
            total = total + ((weights[:, None] * values64[start:stop]).sum(dim=0) * upstream64[group]).sum()
    if not total.requires_grad:
        return torch.zeros_like(values64), torch.zeros_like(logits64)
    return torch.autograd.grad(total, (values64, logits64))


def oracle_check(case, label, actual, expected, like):
    """Stop the run when a result leaves the documented tolerance of float64 math."""
    if actual.dtype != like.dtype or actual.device != like.device or actual.shape != like.shape:
        raise AssertionError(f"{case['name']} {label} returned the wrong dtype, device or shape")
    torch.testing.assert_close(actual.cpu(), expected.to(like.dtype), **FS.TOLERANCES[case["dtype"]],
                               msg=lambda text: f"{case['name']} {label}: {text}")


def leaves(case):
    values, logits, _, _ = case["cuda"]
    return values.detach().requires_grad_(True), logits.detach().requires_grad_(True)


def check_case(case):
    """Compare every route and both backward kernels with float64 math. Return the record and references."""
    values, logits, offsets, upstream = case["cuda"]
    expected_output = FS.oracle(*case["cpu"][:3])
    expected_gradients = gradient_oracle(*case["cpu"])
    record = {}
    references = {"complete_call": {}, "step": {}, "backward_kernel": {}}
    with torch.inference_mode():
        for name in ROUTES:
            output = FORWARD[name](values, logits, offsets)
            torch.cuda.synchronize()
            oracle_check(case, f"{name} forward", output, expected_output, upstream)
            references["complete_call"][name] = output
            record[f"{name}_forward_largest_difference_from_float64"] = FS.largest_difference(output, expected_output)
    leaf_values, leaf_logits = leaves(case)
    for name in ROUTES:
        gradients = STEPS[name](leaf_values, leaf_logits, offsets, upstream)
        torch.cuda.synchronize()
        for label, actual, expected, like in zip(("grad_values", "grad_logits"), gradients,
                                                 expected_gradients, (values, logits)):
            oracle_check(case, f"{name} {label}", actual, expected, like)
            record[f"{name}_{label}_largest_difference_from_float64"] = FS.largest_difference(actual, expected)
        references["step"][name] = gradients
    for name, kernel in BACKWARD_KERNEL.items():
        first = backward_study(case, kernel, 0)[:2]
        again = backward_study(case, kernel, 0)[:2]
        for label, actual, expected, like in zip(("grad_values", "grad_logits"), first,
                                                 expected_gradients, (values, logits)):
            oracle_check(case, f"{name} {label}", actual, expected, like)
        record[f"{name}_repeat_identical_bytes"] = all(FS.same_bytes(a, b) for a, b in zip(first, again))
        references["backward_kernel"][name] = first
    existing, adaptive = references["backward_kernel"]["B0"], references["backward_kernel"]["B1"]
    record["B0_B1_identical_bytes"] = {label: FS.same_bytes(a, b) for label, a, b in
                                       zip(("grad_values", "grad_logits"), existing, adaptive)}
    record["B0_B1_largest_difference"] = {label: FS.largest_difference(a, b) for label, a, b in
                                          zip(("grad_values", "grad_logits"), existing, adaptive)}
    return record, references, (expected_output, expected_gradients)


def results_match(case, label, results, references, expected, likes):
    """True when timed results have the reference bytes. Outside tolerance stops the run."""
    if all(FS.same_bytes(result, reference) for result, reference in zip(results, references)):
        return True
    for result, wanted, like in zip(results, expected, likes):
        oracle_check(case, label, result, wanted, like)
    return False


def series(samples, loads, extra):
    """The forward study's summary and samples, with the card's load in two flat lists beside them.

    A reading NVML refused is stored as -1 in both lists.
    """
    return {**FS.series_record(samples),
            "load_utilization_percent": [-1 if load is None else load[0] for load in loads],
            "load_memory_used_mib": [-1 if load is None else load[1] for load in loads], **extra}


def time_complete(case, plan, references, expected, nvml):
    """Synchronize, read the clock, one call in inference mode, synchronize, read the clock."""
    values, logits, offsets, upstream = case["cuda"]
    samples = {name: [] for name in ROUTES}
    loads = {name: [] for name in ROUTES}
    identical = {name: True for name in ROUTES}
    with FS.Quiet():
        for name in ROUTES:
            for _ in range(plan["warmup"]):
                FORWARD[name](values, logits, offsets)
        torch.cuda.synchronize()
        for round_index in range(plan["rounds"]):
            for name in FS.rotated(list(ROUTES), round_index):
                call = FORWARD[name]
                output = None
                for _ in range(plan["samples"]):
                    output = None
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    output = call(values, logits, offsets)
                    torch.cuda.synchronize()
                    samples[name].append((time.perf_counter_ns() - start) / 1000.0)
                    loads[name].append(nvml.read())
                identical[name] &= results_match(case, f"{name} forward", (output,),
                                                 (references["complete_call"][name],), (expected[0],), (upstream,))
                del output
    return {name: series(samples[name], loads[name], {"last_output_of_each_round_identical_bytes": identical[name]})
            for name in ROUTES}


def time_step(case, plan, references, expected, nvml):
    """Synchronize, read the clock, the output and torch.autograd.grad for both inputs, synchronize, read the clock."""
    values, logits, offsets, upstream = case["cuda"]
    leaf_values, leaf_logits = leaves(case)
    samples = {name: [] for name in ROUTES}
    loads = {name: [] for name in ROUTES}
    identical = {name: True for name in ROUTES}
    with NoCollection():
        for name in ROUTES:
            for _ in range(plan["warmup"]):
                STEPS[name](leaf_values, leaf_logits, offsets, upstream)
        torch.cuda.synchronize()
        for round_index in range(plan["rounds"]):
            for name in FS.rotated(list(ROUTES), round_index):
                step = STEPS[name]
                gradients = None
                for _ in range(plan["samples"]):
                    gradients = None
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    gradients = step(leaf_values, leaf_logits, offsets, upstream)
                    torch.cuda.synchronize()
                    samples[name].append((time.perf_counter_ns() - start) / 1000.0)
                    loads[name].append(nvml.read())
                identical[name] &= results_match(case, f"{name} step", gradients, references["step"][name],
                                                 expected[1], (values, logits))
                del gradients
    return {name: series(samples[name], loads[name], {"last_gradients_of_each_round_identical_bytes": identical[name]})
            for name in ROUTES}


def time_admission(case, plan, nvml):
    """Host times inside _admission_study, one block of repeats per check and round."""
    values, logits, offsets, _ = case["cuda"]
    samples = {name: [] for name in ADMISSION}
    loads = {name: [] for name in ADMISSION}
    with FS.Quiet():
        for name, admission in ADMISSION.items():
            admission_study(values, logits, offsets, admission, plan["warmup"])
        for round_index in range(plan["rounds"]):
            for name in FS.rotated(list(ADMISSION), round_index):
                samples[name].extend(admission_study(values, logits, offsets, ADMISSION[name], plan["samples"]).tolist())
                loads[name].append(nvml.read())
    return {name: series(samples[name], loads[name], {"load_note": "one reading after each block of samples"})
            for name in ADMISSION}


def time_backward_kernel(case, plan, references, expected, nvml):
    """Event pairs inside _backward_study, one block of launches per kernel and round."""
    values, logits, _, _ = case["cuda"]
    samples = {name: [] for name in BACKWARD_KERNEL}
    loads = {name: [] for name in BACKWARD_KERNEL}
    blocks = {name: [] for name in BACKWARD_KERNEL}
    identical = {name: True for name in BACKWARD_KERNEL}
    with FS.Quiet():
        for name, kernel in BACKWARD_KERNEL.items():
            backward_study(case, kernel, plan["warmup"])
        for round_index in range(plan["rounds"]):
            for name in FS.rotated(list(BACKWARD_KERNEL), round_index):
                grad_values, grad_logits, timing = backward_study(case, BACKWARD_KERNEL[name], plan["samples"])
                pairs = [item * 1000.0 for item in timing[:-1].tolist()]
                samples[name].extend(pairs)
                loads[name].append(nvml.read())
                blocks[name].append({"span_us": round(float(timing[-1]) * 1000.0, 3),
                                     "sum_of_pairs_us": round(sum(pairs), 3)})
                identical[name] &= results_match(case, f"{name} kernel", (grad_values, grad_logits),
                                                 references["backward_kernel"][name], expected[1], (values, logits))
    result = {name: series(samples[name], loads[name], {
        "load_note": "one reading after each block of samples", "blocks": blocks[name],
        "gradients_of_each_block_identical_bytes": identical[name]}) for name in BACKWARD_KERNEL}
    if not case["lengths"]:
        for entry in result.values():
            entry["note"] = "No kernel launches for an empty batch. The event pairs enclose no work."
    return result


def kernel_kind(name):
    """Classify a kernel by its identifier. Windows leaves the names mangled, so no template text is used."""
    for identifier, kind in (("validate_contents_parallel", "parallel check"), ("validate_contents", "serial check"),
                             ("pool_forward_adaptive", "adaptive forward"), ("pool_forward", "existing forward"),
                             ("pool_backward_adaptive", "adaptive backward"), ("pool_backward", "existing backward")):
        if identifier in name:
            return kind
    return "other kernel"


def merged_length(intervals):
    total, end = 0.0, None
    for start, stop in sorted(intervals):
        if end is None or start > end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


def summarize_trace(events):
    """For each profiled step, the device work and the host waits the protocol names, in microseconds."""
    steps = sorted((event for event in events if event.get("ph") == "X" and event.get("cat") == "user_annotation"
                    and str(event.get("name", "")).startswith("study step ")), key=lambda event: event["ts"])
    device = [event for event in events if event.get("ph") == "X"
              and event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    runtime = [event for event in events if event.get("ph") == "X" and event.get("cat") in ("cuda_runtime", "cuda_driver")]
    if not device:
        return {"cuda_activity": False, "note": "The trace holds no CUDA activity, so the study goes on without it."}
    summaries = []
    for step in steps:
        begin, end = step["ts"], step["ts"] + step.get("dur", 0)
        inside = [event for event in device if begin <= event["ts"] <= end and "dur" in event]
        calls = [event for event in runtime if begin <= event["ts"] <= end and "dur" in event]
        parts = {}

        def add(kind, duration):
            entry = parts.setdefault(kind, {"count": 0, "total_us": 0.0})
            entry["count"] += 1
            entry["total_us"] = round(entry["total_us"] + duration, 3)

        for event in inside:
            if event["cat"] == "gpu_memset":
                add("memset", event["dur"])
            elif event["cat"] == "gpu_memcpy":
                add("device to host copy" if "DtoH" in event["name"] else "other copy", event["dur"])
            else:
                add(kernel_kind(event["name"]), event["dur"])
        for event in calls:
            if event["name"] in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpyAsync",
                                 "cudaLaunchKernel", "cudaMemsetAsync"):
                add(f"host {event['name']}", event["dur"])
        busy = merged_length([(event["ts"], event["ts"] + event["dur"]) for event in inside])
        summaries.append({"step": step["name"], "span_us": round(step["dur"], 3), "parts": parts,
                          "device_busy_us": round(busy, 3),
                          "host_time_between_device_work_us": round(step["dur"] - busy, 3)})
    return {"cuda_activity": True, "steps": summaries}


LOCAL_PATH = re.compile(r"[A-Za-z]:[\\/]|/home/|/Users/")


def timelines(case, plan, output):
    """Three profiled steps of each route after its warmups, one Chrome trace per route beside the record."""
    values, logits, offsets, upstream = case["cuda"]
    leaf_values, leaf_logits = leaves(case)
    result = {}
    for name in ROUTES:
        step = STEPS[name]
        with NoCollection():
            for _ in range(plan["warmup"]):
                step(leaf_values, leaf_logits, offsets, upstream)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
                for index in range(TIMELINE_STEPS):
                    with record_function(f"study step {index}"):
                        step(leaf_values, leaf_logits, offsets, upstream)
                        torch.cuda.synchronize()
        # The profiler writes the raw trace, which names its own file, into a temporary
        # folder. Only the cleaned text reaches the folder of the record, as a new file.
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "trace.json"
            profiler.export_chrome_trace(str(raw))
            document = json.loads(raw.read_text(encoding="utf-8"))
        document.pop("traceName", None)
        text = json.dumps(document, separators=(",", ":"))
        if LOCAL_PATH.search(text):
            raise AssertionError(f"The {name} trace still holds a local path")
        trace = output.with_name(f"{output.stem}-trace-{name}.json")
        with trace.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
        result[name] = {"trace": trace.name, "trace_sha256": sha256(trace.read_bytes()).hexdigest(),
                        **summarize_trace(document.get("traceEvents", []))}
    return {"case": case["name"], "steps_per_route": TIMELINE_STEPS, "routes": result}


def admission_shares(name, admission, complete):
    _, range_o, range_p = FORWARD_PREDICTIONS[name]
    shares = {}
    for route, (low, high) in (("O", range_o), ("P", range_p)):
        share = 100.0 * admission[route]["summary"]["median_us"] / complete[route]["summary"]["median_us"]
        shares[route] = {"share_percent": round(share, 2), "predicted_range_percent": [low, high],
                         "held": low <= share <= high}
    return shares


def default_readings(medians):
    """The exact reading of no slower and the one with the band, for one row.

    COMPLETE_CALL.md gives both under The default. Neither is chosen here.
    """
    p, o = round(medians["P"] * 20), round(medians["O"] * 20)
    return {"P_median_us": medians["P"], "O_median_us": medians["O"],
            "exactly": p < o, "with_band": not 10 * o < 9 * p}


# The two shapes on which both routes make the same enqueues, see The default in COMPLETE_CALL.md.
EQUAL_WORK_SHAPES = ("empty_batch", "empty_groups")


def decided_reading(name, medians):
    """The third reading of no slower, which alone decides the default and was chosen before this run.

    On the twelve shapes that do work P passes a row when its median is at or
    below the median of O. On the two shapes of equal work it passes when its
    median is at most 10 percent above the median of O. Both compare whole
    twentieths of a microsecond, as judge in forward_study.py does.
    """
    p, o = round(medians["P"] * 20), round(medians["O"] * 20)
    if name in EQUAL_WORK_SHAPES:
        return {"decided_by": "P at most 10 percent above O, equal work", "passes": 10 * p <= 11 * o}
    return {"decided_by": "P at or below O", "passes": p <= o}


def numeric_predictions(entries):
    """The four predictions under The numbers themselves in COMPLETE_CALL.md."""
    repeats = all(entry["correctness"]["B1_repeat_identical_bytes"]
                  and entry["backward_kernel"]["B1"]["gradients_of_each_block_identical_bytes"] for entry in entries)
    float32 = [entry["name"] for entry in entries if entry["dtype"] == "float32"
               and not all(entry["correctness"]["B0_B1_identical_bytes"].values())]
    float64 = max((max(entry["correctness"]["B0_B1_largest_difference"].values())
                   for entry in entries if entry["dtype"] == "float64"), default=0.0)
    return [
        {"predicted": "Two launches of B1 on the same inputs give identical bytes on every shape",
         "measured": repeats, "held": repeats},
        {"predicted": "On every float32 shape B0 and B1 give identical bytes for both gradients",
         "float32_shapes_that_differ": float32, "held": not float32},
        {"predicted": "On every float64 shape the largest B0 and B1 difference in either gradient is below 1e-12",
         "measured": float64, "held": float64 < 1e-12},
        {"predicted": "Every gradient of every route stays inside the documented tolerance of float64 math on the CPU",
         "measured": "every check before timing and every timed block passed, or the run would have stopped",
         "held": True},
    ]


def counter_permission():
    """Whether this machine lets every user read the performance counters. Nothing is changed."""
    if sys.platform != "win32":
        return "not read: only the Windows setting is read here"
    import winreg
    path = r"SYSTEM\CurrentControlSet\Services\nvlddmkm\Global\NVTweak"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            value, _ = winreg.QueryValueEx(key, "RmProfilingAdminOnly")
    except OSError:
        return ("RmProfilingAdminOnly is not set under NVTweak, so this script found no setting that opens the "
                "counters to every user")
    return f"RmProfilingAdminOnly is {value}, so the counters are {'open to every user' if value == 0 else 'for administrators only'}"


def run(arguments):
    started = time.perf_counter()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    plan = SMOKE if arguments.smoke else FULL
    script = Path(__file__).resolve()
    identity = FS.installed_identity(script, arguments.wheel)
    identity["forward_study_sha256"] = sha256(FORWARD_STUDY_PATH.read_bytes()).hexdigest()
    if not torch.cuda.is_available():
        raise AssertionError("An unavailable CUDA device is not a skipped pass")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    properties = torch.cuda.get_device_properties(device)
    FS.declared_environment(properties)
    nvml = Nvml()
    if nvml.read() is None:
        raise SystemExit("NVML gave no reading, so the card's load cannot be recorded")
    readings, reading_lines = FS.utilization_readings()
    if max(readings) > arguments.busy_limit:
        raise SystemExit(f"The card is busy: utilization readings {readings} reach above {arguments.busy_limit} percent")
    record = {
        "schema": "ragged-pool-cuda complete call study 1",
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "date_timezone": "UTC",
        "description": "Complete forward call, forward plus backward step, admission and backward kernel times of "
                       "the old route, the new route and the eager composition on one card. One machine, one "
                       "driver, one toolkit, bounded sizes. No general speed claim.",
        "limits": "One RTX 4090 with unlocked clocks in one Windows machine, torch 2.9.1 with its CUDA 12.8 runtime "
                  "and the sizes N<=4096, 1<=D<=128 and 0<=B<=128. This script checks the card, the platform and "
                  "torch. The toolkit that compiled the wheel is named by the build log, not checked here. JVP and "
                  "double backward are untimed. The step of O and P goes through an autograd.Function in this "
                  "script, while the public pool registers its formula with torch.library.register_autograd.",
        "smoke": bool(arguments.smoke),
        "check_only": bool(arguments.check_only),
        "source_revision": arguments.source_revision,
        "wheel": {"name": arguments.wheel.name, "sha256": sha256(arguments.wheel.read_bytes()).hexdigest()},
        "identity": identity,
        "environment": {
            "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda, "device_count": torch.cuda.device_count(),
            "device_name": properties.name, "capability": f"{properties.major}.{properties.minor}",
            "sm_count": properties.multi_processor_count, "total_memory_bytes": properties.total_memory,
            "driver": FS.nvidia_smi("name,driver_version"),
            "utilization_before_start_percent": readings, "busy_limit_percent": arguments.busy_limit,
            "device_before_start": reading_lines, "device_state_fields": FS.DEVICE_STATE,
            "conditions": FS.conditions(arguments.busy_limit),
            "load_with_each_sample": "NVML through ctypes after the second clock read of each complete call and "
                                     "step sample, and after each block of admission and backward kernel samples, "
                                     "because those samples are taken inside one call of the study operation, "
                                     "in load_utilization_percent and load_memory_used_mib, -1 where NVML refused a "
                                     "reading. NVML's utilization is the share of its own recent sampling period, "
                                     "not of the sample.",
            "nsight_compute": ("ncu is on PATH, and this script runs no profile" if shutil.which("ncu")
                               else "unavailable: ncu is not on PATH, so no profile ran"),
            "counter_permission": counter_permission(),
        },
        "protocol": {
            "seed": FS.SEED,
            "draw": "values, logits and upstream for the fourteen shapes in forward_study.py's order, values and "
                    "logits clamped to [-6,6]. The upstream gradient is the one the forward study drew and left unused.",
            **plan, "band": FS.BAND, "tolerances": FS.TOLERANCES,
            "routes": {"O": "serial check and the existing kernels, through _route_forward and _route_backward",
                       "P": "parallel check and the adaptive kernels with the switch pool uses, through the same routes",
                       "C": "the eager composition of forward_study.py, with its one .item() check of the forward "
                            "inputs, autograd through its operations, and no check of the upstream gradient"},
            "complete_call": "torch.cuda.synchronize, perf_counter_ns, one call in inference mode, "
                             "torch.cuda.synchronize, perf_counter_ns",
            "step": "torch.cuda.synchronize, perf_counter_ns, the output and torch.autograd.grad with the drawn "
                    "upstream for values and logits, torch.cuda.synchronize, perf_counter_ns",
            "admission": "host clock inside _admission_study around the whole admission of the forward inputs, "
                         "after a wait for the stream outside the span, one block per check and round",
            "backward_kernel": "CUDA event pairs inside _backward_study behind a stream hold, one block per kernel "
                               "and round. B0 is the existing kernel, B1 the adaptive one with the switch pool uses.",
            "while_timing": "garbage collection off, inference mode except in the step, one intraop and one "
                            "interop thread",
            "timelines": f"{TIMELINE_STEPS} profiled steps of each route on {TIMELINE_CASE} after its warmups "
                         "and after every timed scope of every case, with CPU and CUDA activity, one Chrome trace "
                         "per route beside this record. In each step's summary, memset counts every gpu_memset in "
                         "the step, PyTorch's own included, kernels are named by the identifiers in their mangled "
                         "names, and host_time_between_device_work_us is the step's span minus the time any device "
                         "work ran, not one gap between two kernels.",
            "relations": {"<": "left median more than 10 percent below the right",
                          "~": "medians within 10 percent of the smaller",
                          "chains": "every pair a chain implies is judged, see judge in forward_study.py"},
            "admission_share": "median of the admission scope over the median of the complete call, same route "
                               "and shape, in percent, held when inside the predicted range with its ends",
            "default": {
                "rows": "the complete call and the step on each of the fourteen shapes, 28 rows, judged in "
                        "twentieths of a microsecond",
                "exactly": "P below O",
                "with_band": "P passes unless O is more than 10 percent below P",
                "decided": "the third reading in COMPLETE_CALL.md, chosen before this run, which alone decides the "
                           "default: P at or below O on the twelve shapes that do work, and P at most 10 percent "
                           "above O on empty_batch and empty_groups",
            },
        },
        "cases": [],
    }
    cases = make_cases(device)
    for case in cases:
        if case["data_sha256"] != FORWARD_STUDY_DATA_SHA256[case["name"]]:
            raise AssertionError(f"{case['name']} does not draw the forward study's data")
    # Correctness first, for every case, before any timing.
    checks = {case["name"]: check_case(case) for case in cases}
    for case in cases:
        correctness, references, expected = checks[case["name"]]
        entry = {"name": case["name"], "group": case["group"], "B": len(case["lengths"]),
                 "N": sum(case["lengths"]), "D": case["width"], "dtype": case["dtype"],
                 "longest_group": max(case["lengths"], default=0), "lengths": case["lengths"],
                 "data_sha256": case["data_sha256"], "matches_forward_study_data": True,
                 "correctness": correctness}
        if not arguments.check_only:
            entry["device_before"] = FS.nvidia_smi(FS.DEVICE_STATE)
            complete = time_complete(case, plan, references, expected, nvml)
            step = time_step(case, plan, references, expected, nvml)
            admission = time_admission(case, plan, nvml)
            kernel = time_backward_kernel(case, plan, references, expected, nvml)
            entry.update({"complete_call": complete, "step": step, "admission": admission, "backward_kernel": kernel})
            medians = {scope: {n: s["summary"]["median_us"] for n, s in result.items()}
                       for scope, result in (("complete_call", complete), ("step", step), ("backward_kernel", kernel))}
            backward_chain = BACKWARD_KERNEL_PREDICTIONS[case["name"]]
            entry["prediction"] = {
                "complete_call": FS.judge(FORWARD_PREDICTIONS[case["name"]][0], medians["complete_call"]),
                "step": FS.judge(STEP_PREDICTIONS[case["name"]], medians["step"]),
                "backward_kernel": None if backward_chain is None else FS.judge(backward_chain, medians["backward_kernel"]),
            }
            entry["admission_share"] = admission_shares(case["name"], admission, complete)
            entry["default"] = {scope: {**default_readings(medians[scope]), **decided_reading(case["name"], medians[scope])}
                                for scope in ("complete_call", "step")}
            entry["device_after"] = FS.nvidia_smi(FS.DEVICE_STATE)
        # The card's copies of the inputs must still be the drawn data.
        entry["inputs_unchanged"] = all(torch.equal(on_card.cpu(), drawn) for on_card, drawn in zip(case["cuda"], case["cpu"]))
        if not entry["inputs_unchanged"]:
            raise AssertionError(f"{case['name']} inputs changed on the card")
        record["cases"].append(entry)
    nvml.close()
    if not arguments.check_only:
        # After every timed scope of every case, with its own warmups.
        record["timelines"] = timelines(next(case for case in cases if case["name"] == TIMELINE_CASE),
                                        plan, arguments.output)
        record["numeric_predictions"] = numeric_predictions(record["cases"])
        judged = [p for case in record["cases"] for p in case["prediction"].values() if p is not None]
        judged += [share for case in record["cases"] for share in case["admission_share"].values()]
        judged += record["numeric_predictions"]
        record["predictions_held"] = sum(p["held"] for p in judged)
        record["predictions_total"] = len(judged)
        rows = [reading for case in record["cases"] for reading in case["default"].values()]
        record["default_readings"] = {
            "rows": len(rows),
            "rows_passing_exactly": sum(row["exactly"] for row in rows),
            "rows_passing_with_band": sum(row["with_band"] for row in rows),
            "rows_passing_decided": sum(row["passes"] for row in rows),
            "every_row_passes_decided": all(row["passes"] for row in rows),
            "note": "The third reading in COMPLETE_CALL.md, chosen before this run, alone decides the default: P at "
                    "or below O on the twelve shapes that do work, and P at most 10 percent above O on "
                    "empty_batch and empty_groups, where both routes do the same work.",
        }
    record["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    return record


def main():
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON record path")
    parser.add_argument("--source-revision", required=True, help="Commit the wheel was built from")
    parser.add_argument("--wheel", type=Path, required=True, help="The installed wheel file, checked against the library")
    parser.add_argument("--smoke", action="store_true", help="Few samples, to check the script, not a study record")
    parser.add_argument("--check-only", action="store_true",
                        help="The identity, the draws and every correctness check, with no timing at all")
    parser.add_argument("--busy-limit", type=int, default=FS.IDLE_LIMIT,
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
    if arguments.smoke and arguments.check_only:
        parser.error("Choose --smoke or --check-only, not both")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    record = run(arguments)
    text = json.dumps(record, indent=1, allow_nan=False) + "\n"
    # Each list of numbers goes on one line, as in forward_study.py.
    text = re.sub(r"\[\n\s*(-?[0-9][0-9.eE+-]*(?:,\n\s*-?[0-9][0-9.eE+-]*)*)\n\s*\]",
                  lambda match: "[" + ", ".join(part.strip() for part in match.group(1).split(",")) + "]", text)
    with arguments.output.open("x", encoding="utf-8") as stream:
        stream.write(text)
    if arguments.check_only:
        print(f"STUDY CHECK PASSED, {len(record['cases'])} cases drawn and checked against float64 math, "
              f"nothing timed, wrote {arguments.output}")
    else:
        print(f"STUDY {'SMOKE ' if arguments.smoke else ''}PASSED, {len(record['cases'])} cases, "
              f"{record['predictions_held']} of {record['predictions_total']} predictions held, "
              f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
