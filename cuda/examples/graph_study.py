"""Time the captured pooling call against the default route and the eager composition.

CUDA_GRAPH.md holds the cost model, the predictions and the protocol this script runs, all
written before anything on this route was timed. It measures one card in one machine with
one driver, one toolkit and the bounded sizes of the companion, and it makes no general
speed claim. With --model it prints the prediction table of the note and touches no card.

A is the default route. D is ragged_pool_deferred called eagerly with its status left on
the card. G replays D alone from buffers that already hold the batch. F is a CapturedPool of
the shape's own size, three copies and the read of the status included, and B is F with the
smallest bucket. C is the eager composition of the forward study, and H replays the same
composition with the result of its check left on the card.

Every route is checked against float64 math on the CPU before any timing, and so is the
last output of every timed block. A replay returns the same memory each time, so that memory
is spoiled before each block, where a replay that wrote nothing would show. A failed check
stops the run. The draws, the judging of a chain
and the reading of the card's load come from forward_study.py and complete_call_study.py
beside this file, so the fourteen shapes get the values and logits of the earlier studies.
"""
import argparse
import ctypes
from hashlib import sha256
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from ragged_pool_cuda import ragged_pool
from ragged_pool_cuda.captured import GROUPS, CapturedPool, bucket_items
from ragged_pool_cuda.deferred import raise_for_status, ragged_pool_deferred


def load_complete_call_study():
    """Load complete_call_study.py from this directory. Python -I leaves the directory off sys.path."""
    path = Path(__file__).resolve().with_name("complete_call_study.py")
    spec = importlib.util.spec_from_file_location("complete_call_study", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


CC, COMPLETE_CALL_STUDY_PATH = load_complete_call_study()
FS = CC.FS

# Written before any timing, from the model's numbers alone. "<" means the left median is
# more than 10 percent below the right one and "~" that they are within 10 percent of the
# smaller. The chains are the card alone, the native routes in the complete call and the
# composition in the complete call. An empty batch launches no pooling kernel, so A has
# nothing to time on the card there.
PREDICTIONS = {
    "empty_batch": ("D ~ G", "G < D ~ F < A", "G < H < C"),
    "empty_groups": ("A < D ~ G", "G < F < D < A", "G < H < C"),
    "singletons": ("A < D ~ G", "G < D ~ F < A", "G < H < C"),
    "many_short": ("A < D ~ G", "G < D ~ F < A", "G < H < C"),
    "balanced": ("A < D ~ G", "G < D ~ F < A", "G < H < C"),
    "skewed": ("A ~ D ~ G", "G < D ~ F ~ A", "G < H < C"),
    "one_long": ("A ~ D ~ G", "G < D ~ F ~ A", "G < H < C"),
    "wide": ("A < D ~ G", "G < D < F < A", "G < H < C"),
    "full_batch_float32": ("A < D ~ G", "G < D < F ~ A", "G < H < C"),
    "full_batch_float64": ("A < D ~ G", "G < D < A ~ F", "G < H < C"),
    "one_full_group": ("A ~ D ~ G", "G ~ D ~ A ~ F", "G < H < C"),
    "narrowest_full_batch": ("A < D ~ G", "G < D ~ F < A", "G < H < C"),
    "skewed_full_batch": ("A ~ D ~ G", "G ~ D ~ F ~ A", "H < G < C"),
    "widest_singletons": ("A < D ~ G", "G < D ~ F < A", "G < H < C"),
}
SCOPES = ("card_only", "native_routes", "composition")

# The medians the model starts from, in microseconds: the adaptive kernel on December 24, 2026
# and the eager composition on the same day, or on December 15 for the three shapes whose host
# was slower on the 24th.
RECORDED = {
    "empty_batch": (0.0, 346.85), "empty_groups": (3.2, 351.1), "singletons": (5.1, 616.25),
    "many_short": (6.1, 585.05), "balanced": (8.2, 570.55), "skewed": (89.1, 631.15),
    "one_long": (133.1, 793.45), "wide": (10.2, 643.65), "full_batch_float32": (9.2, 618.4),
    "full_batch_float64": (8.2, 619.65), "one_full_group": (286.7, 813.1),
    "narrowest_full_batch": (6.1, 707.85), "skewed_full_batch": (340.0, 754.25),
    "widest_singletons": (5.1, 629.2),
}
# What the eager composition took on the shapes with items and no group of 1000, by record.
USUAL_COMPOSITION = {"skewed": 617.0, "one_long": 617.0, "one_full_group": 617.0, "skewed_full_batch": 641.0}
EVENT_PAIR, GAP, ADMISSION_BLOCK = 2.8, 1.35, 2048
HOST_PART = (10.0, 20.0)     # of G, beyond the model's time on the card
HOST_MARGIN = 30.0           # of A above G
BUCKET_COST = (5.0, 30.0)    # of B above F

NATIVE = ("A", "D", "G", "F")
CARD = ("A", "D", "G")
HOLD_SIDE = 2048  # one float64 product of this side keeps the card busy for several milliseconds
TIMELINE_CASE, TIMELINE_STEPS = "full_batch_float32", 3
OUTCOME_CASE, OUTCOME_CALLS = "balanced", 5
OUTCOMES = ("pool", "deferred", "composition")
# An observation without a prediction, added after a short run and before any timing. CUDA_GRAPH.md says why.
OTHER_LAUNCHER = "composition_other_launcher"
LAUNCHER_SETTING = "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER"


def model(name, groups, count, width, dtype):
    """The numbers of the cost model for one shape: the card's time and the complete call of each route."""
    kernel, composition = RECORDED[name]
    entries = (groups + 1) + count * width + count
    check = 1.5 + (3.6 if dtype == "float64" else 2.6) * entries / 528513
    memset = 0.35 + GAP if entries > ADMISSION_BLOCK else 0.0
    card = memset + check + (GAP + kernel - EVENT_PAIR if groups else 0.0)
    eager = 55.0 + kernel if count else 55.0 if groups else 41.5
    deferred = eager - (16.0 if groups else 10.0)
    replay = 15.0 + card
    moved = 2 * ((8 if dtype == "float64" else 4) * (count * width + count) + 8 * (groups + 1)) / 0.8e6
    captured = replay + (3 * 6.0 if count else 6.0 + 2 * 1.0) + moved + 8.0  # Copies, bytes and the read.
    if count:
        kernels = 77.0 + 53 * GAP + max(0.0, composition - USUAL_COMPOSITION.get(name, composition))
    else:
        kernels = 35 * 77.0 / 54 + 34 * GAP  # The shorter branch, at the mean duration of the 54 launches.
    return {"card": card, "D card": EVENT_PAIR + card, "A card": kernel,
            "A": eager, "D": deferred, "G": replay, "F": captured, "C": composition, "H": 15.0 + kernels}


def link(low, high):
    """The relation of two model numbers, or the nearer one in the gap where neither holds."""
    if low < 0.9 * high:
        return "<"
    past = (high - low) - 0.1 * low
    return "~" if past <= 0 or past <= low - 0.9 * high else "<"


def chain(numbers):
    names = sorted(numbers, key=numbers.get)
    return names[0] + "".join(f" {link(numbers[a], numbers[b])} {b}" for a, b in zip(names, names[1:]))


def model_chains(numbers, groups):
    card = {"D": numbers["D card"], "G": numbers["D card"]}
    if groups:
        card = {"A": numbers["A card"], **card}
    return (chain(card), chain({name: numbers[name] for name in NATIVE}),
            chain({name: numbers[name] for name in ("G", "H", "C")}))


def definitions():
    return [(name, len(lengths), sum(lengths), width, dtype)
            for entries in (FS.CPU_CASES, FS.BOUND_CASES) for name, lengths, width, dtype in entries]


def print_model():
    """Print the prediction table of the note, and fail when a chain above is not the model's."""
    print("| Case | Record, `A` | Model, `D` and `G` | On the card | Model of the call, `A / D / G / F` "
          "| Native routes | Model, `H / C` | Composition |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, groups, count, width, dtype in definitions():
        numbers = model(name, groups, count, width, dtype)
        chains = model_chains(numbers, groups)
        if chains != PREDICTIONS[name]:
            raise AssertionError(f"{name}: the model gives {chains} and the prediction says {PREDICTIONS[name]}")
        card, native, composed = (f"`{item}`".replace("~", "≈") for item in chains)
        print(f"| {name.replace('_', ' ').capitalize()} | {numbers['A card']:.1f} | ".replace("| 0.0 |", "|  |")
              + f"{numbers['D card'] + 1e-9:.1f} | {card} | " + " / ".join(f"{numbers[item]:.0f}" for item in NATIVE)
              + f" | {native} | {numbers['H']:.0f} / {numbers['C']:.0f} | {composed} |")


def composition_deferred(values, logits, offsets):
    """composition of forward_study.py with the result of its check returned instead of read.

    Nothing here waits for that result, so the operations after the check would use a bad
    offset as an index. The study replays it on checked batches only.
    """
    count = values.shape[0]
    invalid = (offsets[0] != 0) | (offsets[-1] != count) | (offsets < 0).any() | (offsets > count).any()
    invalid = invalid | (offsets[1:] < offsets[:-1]).any()
    for tensor in (values, logits):
        invalid = invalid | ~torch.isfinite(tensor).all() | (tensor.abs() > 1000).any()
    return FS.composition_known_valid(values, logits, offsets), invalid


class Routes:
    """The callables of one shape. Each takes the inputs and returns the pooled rows."""

    def __init__(self, case):
        values, logits, offsets, _ = case["cuda"]
        groups, count, width = len(case["lengths"]), values.shape[0], case["width"]
        own = CapturedPool(count, groups, width, values.dtype)
        own.load(values, logits, offsets)  # G replays from buffers that hold the batch.
        static = tuple(tensor.clone() for tensor in (values, logits, offsets))
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad():
            composition_deferred(*static)
            with torch.cuda.graph(graph):
                pooled, invalid = composition_deferred(*static)
        self.own, self.graph, self.static, self.pooled, self.invalid = own, graph, static, pooled, invalid
        self.padded, self.deferred_status = None, None

        def deferred(values, logits, offsets):
            output, self.deferred_status = ragged_pool_deferred(values, logits, offsets)
            return output

        def replay(values, logits, offsets):
            own.graph.replay()
            return own._pooled

        def captured(pool):
            def call(values, logits, offsets):
                output, status = pool(values, logits, offsets)
                raise_for_status(status)
                return output
            return call

        def replay_composition(values, logits, offsets):
            graph.replay()
            return pooled

        self.calls = {"A": CC.route_forward(CC.PARALLEL, CC.ADAPTIVE),
                      "D": deferred, "G": replay, "F": captured(own), "C": FS.composition, "H": replay_composition}
        self.bucket = None
        if (count, groups) not in ((256, GROUPS), (1024, GROUPS), (4096, GROUPS)):
            try:
                self.bucket = bucket_items(count, groups)
            except RuntimeError:
                pass  # 128 groups and too few items for a bucket. The note names these shapes.
        if self.bucket is not None:
            self.padded = CapturedPool(self.bucket, GROUPS, width, values.dtype)
            self.calls["B"] = captured(self.padded)

    def spoil(self):
        """Fill what the graphs write with NaN and with codes no check gives, outside any timed span."""
        with torch.no_grad():
            for pool in (self.own, self.padded):
                if pool is not None:
                    pool._pooled.fill_(float("nan"))
                    pool.status.fill_(-1)
            self.pooled.fill_(float("nan"))
            self.invalid.fill_(True)

    def check_status(self):
        """The last status of D and of each graph, and the composition's check, must say the batch was valid."""
        raise_for_status(self.deferred_status)
        raise_for_status(self.own.status)
        if self.padded is not None:
            raise_for_status(self.padded.status)
        if bool(self.invalid.item()):
            raise AssertionError("the captured composition refused a valid batch")


class Meter(CC.Nvml):
    """The load reading of complete_call_study.py with the card's SM clock beside it, read first."""

    SM_CLOCK = 1  # NVML_CLOCK_SM of nvmlClockType_t

    def __init__(self):
        super().__init__()
        self.library.nvmlDeviceGetClockInfo.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
        self.clock = ctypes.c_uint()

    def read(self):
        """[utilization percent, MiB in use, SM clock in MHz], or None when NVML refused one of them."""
        refused = self.library.nvmlDeviceGetClockInfo(self.handle, self.SM_CLOCK, ctypes.byref(self.clock)) != 0
        load = super().read()
        return None if refused or load is None else [*load, self.clock.value]


def series(samples, readings, extra):
    """The series of complete_call_study.py with the SM clock in a third list, -1 where NVML refused a reading."""
    clocks = [-1 if reading is None else reading[2] for reading in readings]
    return CC.series(samples, readings, {"sm_clock_mhz": clocks, **extra})


class Hold:
    """Double precision products that keep the stream busy while the host enqueues timed calls."""

    def __init__(self, device):
        self.matrix = torch.ones(HOLD_SIDE, HOLD_SIDE, dtype=torch.float64, device=device)
        self.product = torch.empty_like(self.matrix)
        self.count = 1

    def start(self):
        for _ in range(self.count):
            torch.mm(self.matrix, self.matrix, out=self.product)


def held_calls(call, inputs, repeats, hold):
    """Event pairs around whole calls behind a stream hold. Returns the last output, the pairs and the span."""
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(repeats)]
    held = torch.cuda.Event()
    for pair in events:  # An event is created on its first record, so that happens before the hold.
        for event in pair:
            event.record()
    held.record()
    torch.cuda.synchronize()
    for _ in range(5):
        hold.start()
        held.record()
        for start, stop in events:
            start.record()
            output = call(*inputs)
            stop.record()
        still_held = not held.query()
        torch.cuda.synchronize()
        if still_held:
            break
        hold.count *= 4  # The card may have waited for the host inside a pair, so run the block again.
    else:
        raise AssertionError("the stream hold ended before the host enqueued the timed calls")
    pairs = [start.elapsed_time(stop) * 1000.0 for start, stop in events]
    return output, pairs, events[0][0].elapsed_time(events[-1][1]) * 1000.0


def native_launches(case, repeats):
    """The same pairs around the adaptive kernel alone, inside _forward_study."""
    values, logits, offsets, _ = case["cuda"]
    output, timing = torch.ops.ragged_pool_cuda._forward_study.default(
        values, logits, offsets, CC.ADAPTIVE, FS.switch_for_width(case["width"]), repeats)
    times = [item * 1000.0 for item in timing.tolist()]
    return output, times[:-1], times[-1]


def check_case(case, routes):
    """Compare every route with float64 math on the CPU, and the native ones with A byte for byte."""
    values, logits, offsets, upstream = case["cuda"]
    expected = FS.oracle(*case["cpu"][:3])
    outputs, record = {}, {}
    routes.spoil()
    with torch.inference_mode():
        for name, call in routes.calls.items():
            output = call(values, logits, offsets).clone()
            torch.cuda.synchronize()
            CC.oracle_check(case, name, output, expected, upstream)
            outputs[name] = output
            record[f"{name}_largest_difference_from_float64"] = FS.largest_difference(output, expected)
    routes.check_status()
    for name in ("D", "G", "F", "B"):
        if name in outputs:
            record[f"{name}_A_identical_bytes"] = FS.same_bytes(outputs[name], outputs["A"])
            if not record[f"{name}_A_identical_bytes"]:
                raise AssertionError(f"{case['name']}: {name} does not give the bytes of the default route")
    record["H_C_identical_bytes"] = FS.same_bytes(outputs["H"], outputs["C"])
    return record, outputs, expected


def time_complete(case, routes, plan, references, expected, nvml):
    """Synchronize, read the clock, one call in inference mode, synchronize, read the clock."""
    values, logits, offsets, upstream = case["cuda"]
    calls, names = routes.calls, list(routes.calls)
    samples, loads = {name: [] for name in names}, {name: [] for name in names}
    identical = {name: True for name in names}
    with FS.Quiet():
        for name in names:
            for _ in range(plan["warmup"]):
                calls[name](values, logits, offsets)
        torch.cuda.synchronize()
        for round_index in range(plan["rounds"]):
            for name in FS.rotated(names, round_index):
                call = calls[name]
                output = None
                routes.spoil()
                for _ in range(plan["samples"]):
                    output = None
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    output = call(values, logits, offsets)
                    torch.cuda.synchronize()
                    samples[name].append((time.perf_counter_ns() - start) / 1000.0)
                    loads[name].append(nvml.read())
                identical[name] &= CC.results_match(case, name, (output,), (references[name],), (expected,), (upstream,))
                del output
        # Every graph was spoiled before the last block, so each one replays once more for the check.
        for name in names:
            calls[name](values, logits, offsets)
    routes.check_status()
    return {name: series(samples[name], loads[name], {"last_output_of_each_round_identical_bytes": identical[name]})
            for name in names}


def time_card(case, routes, plan, references, expected, nvml, hold):
    """One block per route and round. A is its kernel alone, D and G are the whole call."""
    inputs, upstream = case["cuda"][:3], case["cuda"][3]

    def block(name, repeats):
        routes.spoil()
        return native_launches(case, repeats) if name == "A" else held_calls(routes.calls[name], inputs, repeats, hold)

    samples, loads = {name: [] for name in CARD}, {name: [] for name in CARD}
    blocks, identical = {name: [] for name in CARD}, {name: True for name in CARD}
    with FS.Quiet():
        for name in CARD:
            block(name, plan["warmup"])
        for round_index in range(plan["rounds"]):
            for name in FS.rotated(list(CARD), round_index):
                output, pairs, span = block(name, plan["samples"])
                samples[name].extend(pairs)
                loads[name].append(nvml.read())
                blocks[name].append({"span_us": round(span, 3), "sum_of_pairs_us": round(sum(pairs), 3)})
                identical[name] &= CC.results_match(case, f"{name} on the card", (output,), (references[name],),
                                                    (expected,), (upstream,))
    result = {name: series(samples[name], loads[name], {
        "load_note": "one reading of the load and the SM clock after each block of samples", "blocks": blocks[name],
        "output_of_each_block_identical_bytes": identical[name]}) for name in CARD}
    if not case["lengths"]:
        result["A"]["note"] = "No kernel launches for an empty batch. The event pairs enclose no work."
    return result


def kernel_kind(name):
    """The kinds of complete_call_study.py with the guarded kernel of the deferred route told apart."""
    return "guarded adaptive forward" if "pool_forward_adaptive_guarded" in name else CC.kernel_kind(name)


def summarize_trace(events):
    """What each profiled call did on the card and on the host, in microseconds."""
    steps = sorted((event for event in events if event.get("ph") == "X" and event.get("cat") == "user_annotation"
                    and str(event.get("name", "")).startswith("study step ")), key=lambda event: event["ts"])
    device = [event for event in events if event.get("ph") == "X" and "dur" in event
              and event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    host = [event for event in events if event.get("ph") == "X" and "dur" in event
            and event.get("cat") in ("cuda_runtime", "cuda_driver")]
    if not device:
        return {"cuda_activity": False, "note": "The trace holds no CUDA activity, so the study goes on without it."}
    summaries = []
    for step in steps:
        begin, end = step["ts"], step["ts"] + step.get("dur", 0)
        on_card = sorted((event for event in device if begin <= event["ts"] <= end), key=lambda event: event["ts"])
        calls = {}
        for event in host:
            if begin <= event["ts"] <= end:
                entry = calls.setdefault(event["name"], {"count": 0, "total_us": 0.0})
                entry["count"] += 1
                entry["total_us"] = round(entry["total_us"] + event["dur"], 3)
        spans = [(event["ts"], event["ts"] + event["dur"]) for event in on_card]
        summaries.append({
            "step": step["name"], "step_us": round(step["dur"], 3),
            "on_card": [{"what": event["cat"] if event["cat"] != "kernel" else kernel_kind(event["name"]),
                         "start_us": round(event["ts"] - begin, 3), "duration_us": round(event["dur"], 3)}
                        for event in on_card],
            "card_span_us": round(max(stop for _, stop in spans) - spans[0][0], 3) if spans else 0.0,
            "card_busy_us": round(CC.merged_length(spans), 3), "host_calls": calls})
    return {"cuda_activity": True, "steps": summaries}


def timelines(case, routes, plan, output):
    """Three profiled calls of A, D and G after their warmups, one Chrome trace per route beside the record."""
    inputs, result = case["cuda"][:3], {}
    for name in CARD:
        call = routes.calls[name]
        with FS.Quiet():
            for _ in range(plan["warmup"]):
                call(*inputs)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
                for index in range(TIMELINE_STEPS):
                    with record_function(f"study step {index}"):
                        call(*inputs)
                        torch.cuda.synchronize()
        # The raw trace names its own file, so it goes to a temporary folder and only the
        # cleaned text reaches the folder of the record, as a new file.
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "trace.json"
            profiler.export_chrome_trace(str(raw))
            document = json.loads(raw.read_text(encoding="utf-8"))
        document.pop("traceName", None)
        text = json.dumps(document, separators=(",", ":"))
        if CC.LOCAL_PATH.search(text):
            raise AssertionError(f"The {name} trace still holds a local path")
        trace = output.with_name(f"{output.stem}-trace-{name}.json")
        with trace.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
        result[name] = {"trace": trace.name, "trace_sha256": sha256(trace.read_bytes()).hexdigest(),
                        **summarize_trace(document.get("traceEvents", []))}
    return {"case": case["name"], "steps_per_route": TIMELINE_STEPS, "routes": result}


def compile_outcome(name):
    """Run one function under mode="reduce-overhead" and print what the mode did with it as JSON.

    It runs in a process of its own, because a recording that fails can leave the stream in capture.
    """
    import logging

    from torch._dynamo.utils import counters

    torch._logging.set_logs(perf_hints=True)
    messages = []

    class Records(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    for logger in ("torch._inductor.cudagraph_utils", "torch._inductor.compile_fx"):
        for target in (logging.getLogger(logger), logging.getLogger(logger + ".__perf_hints")):
            target.addHandler(Records())
    device = torch.device("cuda", 0)
    case = next(item for item in CC.make_cases(device) if item["name"] == OUTCOME_CASE)
    inputs = case["cuda"][:3]
    function = {"pool": ragged_pool, "deferred": ragged_pool_deferred, "composition": FS.composition,
                OTHER_LAUNCHER: FS.composition}[name]
    compiled = torch.compile(function, mode="reduce-overhead", dynamic=False)
    result = {"function": name, "static_launcher": torch._inductor.config.use_static_cuda_launcher,
              "calls": 0, "errors": []}
    outputs = []
    with torch.no_grad():
        eager = function(*inputs)
        try:
            for _ in range(OUTCOME_CALLS):
                torch.compiler.cudagraph_mark_step_begin()
                output = compiled(*inputs)
                outputs.append((output if torch.is_tensor(output) else output[0]).clone())
                result["calls"] += 1
        except Exception as error:  # The outcome is the record, whatever its class.
            result["errors"] = error_chain(error)
    from torch._inductor.cudagraph_trees import get_manager

    manager = get_manager(0, create_if_none_exists=False)
    result.update({
        "graphs_recorded": 0 if manager is None else count_graphs(manager.roots),
        "cudagraph_skips": counters["inductor"].get("cudagraph_skips", 0),
        "graph_breaks": [clean(key.strip().splitlines()[0]) for key in counters["graph_break"]],
        "messages": sorted({clean(message.splitlines()[0]) for message in messages if "cudagraph" in message.lower()})})
    if not result["errors"]:
        reference = eager if torch.is_tensor(eager) else eager[0]
        result["every_output_matches_eager"] = all(
            torch.allclose(output, reference, rtol=2e-5, atol=2e-6) for output in outputs)
    print("OUTCOME " + json.dumps(result))


def count_graphs(nodes_by_function):
    """The graphs in a tree of recordings. A graph that follows another one is its child."""
    return sum(1 + count_graphs(node.children) for nodes in (nodes_by_function or {}).values() for node in nodes)


def clean(text):
    """One line without links, local paths or double quotes. A path goes up to its closing quote or the end.

    The check of the finished record would read a letter, a colon and an escape of JSON as the start
    of a path, so double quotes become single ones and everything outside printable ASCII a "?".
    """
    text = re.sub(r"[^ -~]", "?", " ".join(text.split()))
    text = re.sub(r"\b(?!file:)\w+://[^\s\"]*", "<link>", text)
    return re.sub(r"""(?:\bfile:/+|[A-Za-z]:[\\/]|\\\\|/home/|/Users/|/tmp/)[^"]*""", "<path>", text).replace('"', "'")


def error_chain(error):
    """The class and the first two lines of an error and of every error it replaced or was raised from.

    Leaving a capture raises an error of its own when the capture failed, so the error that
    names the reason can stand behind the one that reached the caller.
    """
    chain, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        lines = [line.strip() for line in str(error).splitlines() if line.strip()]
        chain.append({"type": type(error).__name__, "message": " ".join(clean(line) for line in lines[:2])})
        error = error.__cause__ or error.__context__
    return chain


def compile_outcomes():
    """Each function in a process of its own. A child that hangs or dies is an outcome and not the end of the run."""
    result = []
    for name in (*OUTCOMES, OTHER_LAUNCHER):
        problem = None
        environment = {key: value for key, value in os.environ.items() if key != LAUNCHER_SETTING}
        if name == OTHER_LAUNCHER:
            environment[LAUNCHER_SETTING] = "0"
        try:
            completed = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--compile-outcome", name],
                                       env=environment, capture_output=True, text=True, timeout=300, check=False)
            found = [line for line in completed.stdout.splitlines() if line.startswith("OUTCOME ")]
            if not found:
                problem = {"type": "process", "message": f"exit code {completed.returncode} and no outcome"}
        except subprocess.TimeoutExpired:
            problem = {"type": "process", "message": "no outcome after 300 seconds"}
        result.append(json.loads(found[-1][8:]) if problem is None else
                      {"function": name, "calls": 0, "errors": [problem]})
    return result


def check_setting():
    """The outcomes name the default pool, and Inductor builds no graph for the card without Triton."""
    for name in ("RAGGED_POOL_CUDA_ADMISSION", "RAGGED_POOL_CUDA_FORWARD"):
        if os.environ.get(name):
            raise SystemExit(f"Unset {name}. The study times the default route, and its child processes inherit the setting")
    from torch.utils._triton import has_triton
    if not has_triton():
        raise SystemExit("Install Triton first. Without it every reduce-overhead outcome is a missing compiler")


def graph_scheduling():
    """The Windows setting for hardware accelerated GPU scheduling, read and never written."""
    if sys.platform != "win32":
        return "not Windows"
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers") as key:
            value, _ = winreg.QueryValueEx(key, "HwSchMode")
    except OSError as error:
        return f"unreadable: {type(error).__name__}"
    return {"HwSchMode": value, "meaning": {1: "off", 2: "on"}.get(value, "unknown")}


def numeric_predictions(entries):
    """The three predictions about the floor of a call."""
    host, margin, bucket = {}, {}, {}
    for entry in entries:
        median = {name: item["summary"]["median_us"] for name, item in entry["complete_call"].items()}
        if entry["N"]:
            host[entry["name"]] = round(median["G"] - entry["model"]["card"], 3)
            margin[entry["name"]] = round(median["A"] - median["G"], 3)
        if "B" in median:
            bucket[entry["name"]] = round(median["B"] - median["F"], 3)
    return [
        {"predicted": "On the twelve shapes with items the complete call of G takes 10 to 20 microseconds more than "
                      "the model's time on the card", "measured_us": host,
         "held": all(HOST_PART[0] <= item <= HOST_PART[1] for item in host.values())},
        {"predicted": "On the same shapes A takes at least 30 microseconds more than G in the complete call",
         "measured_us": margin, "held": all(item >= HOST_MARGIN for item in margin.values())},
        {"predicted": "On the seven shapes a bucket serves without being filled, B takes 5 to 30 microseconds more "
                      "than F", "measured_us": bucket,
         "held": all(BUCKET_COST[0] <= item <= BUCKET_COST[1] for item in bucket.values())},
    ]


def outcome_predictions(outcomes):
    """The three predictions about mode="reduce-overhead"."""
    found = {item["function"]: item for item in outcomes}

    def captured(item):
        return (not item["errors"] and not item.get("cudagraph_skips") and bool(item.get("graphs_recorded"))
                and item.get("every_output_matches_eager", False))

    pool, composition = found["pool"], found["composition"]
    # The first call only runs the function, so a recording that fails does so in a later call.
    # Leaving a failed capture raises an error of its own, and that one does not name the wait.
    wait = any("not permitted when stream is capturing" in item["message"] for item in pool["errors"])
    # check_metadata can break the function too, before anything a graph would hold.
    breaks = sum("item()" in item for item in composition.get("graph_breaks", []))
    return [
        {"predicted": "The mode tries to record pool, and the recording fails with a CUDA error about the wait",
         "held": pool["calls"] >= 1 and not pool.get("cudagraph_skips") and wait},
        {"predicted": "ragged_pool_deferred is captured without a skip", "held": captured(found["deferred"])},
        {"predicted": "The composition breaks into two graphs at its .item() and both are captured",
         "held": captured(composition) and composition["graphs_recorded"] == 2
                 and breaks == 1},
    ]


def run(arguments):
    started = time.perf_counter()
    check_setting()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    plan = FS.SMOKE if arguments.smoke else FS.FULL
    script = Path(__file__).resolve()
    identity = FS.installed_identity(script, arguments.wheel)
    identity["complete_call_study_sha256"] = sha256(COMPLETE_CALL_STUDY_PATH.read_bytes()).hexdigest()
    identity["forward_study_sha256"] = sha256(CC.FORWARD_STUDY_PATH.read_bytes()).hexdigest()
    if not torch.cuda.is_available():
        raise AssertionError("An unavailable CUDA device is not a skipped pass")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    properties = torch.cuda.get_device_properties(device)
    FS.declared_environment(properties)
    nvml = Meter()
    if nvml.read() is None:
        raise SystemExit("NVML gave no reading, so the card's load and clock cannot be recorded")
    readings, reading_lines = FS.utilization_readings()
    if max(readings) > arguments.busy_limit:
        raise SystemExit(f"The card is busy: utilization readings {readings} reach above {arguments.busy_limit} percent")
    record = {
        "schema": "ragged-pool-cuda graph capture study 1",
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "date_timezone": "UTC",
        "description": "Complete call and card only times of the pooling call captured in a CUDA graph, the eager "
                       "default route, the eager composition and the captured composition on one card. One machine, "
                       "one driver, one toolkit, bounded sizes. No general speed claim.",
        "limits": "One RTX 4090 with unlocked clocks in one Windows machine, torch 2.9.1 with its CUDA 12.8 runtime "
                  "and the sizes N<=4096, 1<=D<=128 and 0<=B<=128. Forward only. The time to capture a graph and the "
                  "memory it holds are not timed.",
        "smoke": bool(arguments.smoke),
        "source_revision": arguments.source_revision,
        "wheel": {"name": arguments.wheel.name, "sha256": sha256(arguments.wheel.read_bytes()).hexdigest()},
        "identity": identity,
        "environment": {
            "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda,
            "triton_windows": importlib.metadata.version("triton-windows"),
            "hardware_accelerated_gpu_scheduling": graph_scheduling(),
            "device_count": torch.cuda.device_count(), "device_name": properties.name,
            "capability": f"{properties.major}.{properties.minor}", "sm_count": properties.multi_processor_count,
            "total_memory_bytes": properties.total_memory, "driver": FS.nvidia_smi("name,driver_version"),
            "utilization_before_start_percent": readings, "busy_limit_percent": arguments.busy_limit,
            "device_before_start": reading_lines, "device_state_fields": FS.DEVICE_STATE,
            "conditions": FS.conditions(arguments.busy_limit),
            "load_with_each_sample": "NVML after the second time reading of each complete call and after each block of "
                                     "card only samples, -1 in all three lists where NVML refused any of them. "
                                     "NVML's utilization is the share of its own recent sampling period, not of the "
                                     "sample. The SM clock in MHz is read first, as NVML's current clock.",
        },
        "protocol": {
            "seed": FS.SEED, **plan, "band": FS.BAND, "tolerances": FS.TOLERANCES,
            "routes": {"A": "the default route, parallel check, host wait and adaptive kernel, through _route_forward",
                       "D": "ragged_pool_deferred called eagerly, its status left on the card",
                       "G": "the replay of D alone, from static buffers that hold the batch",
                       "F": "a CapturedPool of the shape's own size, its copies, its replay and the read of the status",
                       "B": "F with the smallest bucket that fits, on the shapes that do not fill it",
                       "C": "the eager composition of forward_study.py with its one .item() check",
                       "H": "the replay of the same composition with the result of its check left on the card"},
            "complete_call": "torch.cuda.synchronize, perf_counter_ns, one call in inference mode, "
                             "torch.cuda.synchronize, perf_counter_ns",
            "card_only": "CUDA event pairs behind a stream hold. A around its kernel inside _forward_study, D and G "
                         "around the whole call from Python behind float64 matrix products",
            "relations": {"<": "left median more than 10 percent below the right",
                          "~": "medians within 10 percent of the smaller",
                          "chains": "every pair a chain implies is judged, see judge in forward_study.py"},
        },
        "cases": [],
    }
    cases = CC.make_cases(device)
    for case in cases:
        if case["data_sha256"] != CC.FORWARD_STUDY_DATA_SHA256[case["name"]]:
            raise AssertionError(f"{case['name']} does not draw the forward study's data")
    routes = {case["name"]: Routes(case) for case in cases}
    checks = {case["name"]: check_case(case, routes[case["name"]]) for case in cases}  # Before any timing.
    # These need no quiet card, and a problem in them shows before the timing and not after it.
    record["reduce_overhead"] = {"case": OUTCOME_CASE, "calls": OUTCOME_CALLS, "outcomes": compile_outcomes()}
    if CC.LOCAL_PATH.search(json.dumps(record["reduce_overhead"])):
        raise AssertionError("An outcome still holds a local path")
    hold = Hold(device)
    for case in cases:
        name = case["name"]
        correctness, references, expected = checks[name]
        groups, count = len(case["lengths"]), sum(case["lengths"])
        entry = {"name": name, "B": groups, "N": count, "D": case["width"],
                 "dtype": case["dtype"], "longest_group": max(case["lengths"], default=0), "lengths": case["lengths"],
                 "data_sha256": case["data_sha256"], "matches_forward_study_data": True, "correctness": correctness,
                 "bucket_items": routes[name].bucket,
                 "model": {key: round(value, 3)
                           for key, value in model(name, groups, count, case["width"], case["dtype"]).items()},
                 "device_before": FS.nvidia_smi(FS.DEVICE_STATE)}
        complete = time_complete(case, routes[name], plan, references, expected, nvml)
        card = time_card(case, routes[name], plan, references, expected, nvml, hold)
        medians = [{key: item["summary"]["median_us"] for key, item in scope.items()} for scope in (card, complete, complete)]
        entry.update({"complete_call": complete, "card_only": card,
                      "prediction": {scope: FS.judge(predicted, found)
                                     for scope, predicted, found in zip(SCOPES, PREDICTIONS[name], medians)},
                      "device_after": FS.nvidia_smi(FS.DEVICE_STATE)})
        # The card's copies of the inputs must still be the drawn data.
        entry["inputs_unchanged"] = all(torch.equal(on_card.cpu(), drawn) for on_card, drawn in zip(case["cuda"], case["cpu"]))
        if not entry["inputs_unchanged"]:
            raise AssertionError(f"{name} inputs changed on the card")
        record["cases"].append(entry)
    nvml.close()
    timeline_case = next(case for case in cases if case["name"] == TIMELINE_CASE)
    record["timelines"] = timelines(timeline_case, routes[TIMELINE_CASE], plan, arguments.output)
    record["numeric_predictions"] = numeric_predictions(record["cases"])
    record["reduce_overhead_predictions"] = outcome_predictions(record["reduce_overhead"]["outcomes"])
    judged = [item for case in record["cases"] for item in case["prediction"].values()]
    judged += record["numeric_predictions"] + record["reduce_overhead_predictions"]
    record["predictions_held"] = sum(item["held"] for item in judged)
    record["predictions_total"] = len(judged)
    record["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    return record


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON record path")
    parser.add_argument("--source-revision", help="Commit the wheel was built from")
    parser.add_argument("--wheel", type=Path, help="The installed wheel file, checked against the library")
    parser.add_argument("--smoke", action="store_true", help="Few samples, to check the script, not a study record")
    parser.add_argument("--busy-limit", type=int, default=FS.IDLE_LIMIT,
                        help="Refuse to time when any of five utilization readings exceeds this percent")
    parser.add_argument("--model", action="store_true", help="Print the prediction table of the note and stop")
    parser.add_argument("--compile-outcome", choices=(*OUTCOMES, OTHER_LAUNCHER), help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.model:
        return print_model()
    if arguments.compile_outcome:
        return compile_outcome(arguments.compile_outcome)
    if arguments.output is None or arguments.wheel is None or arguments.source_revision is None:
        parser.error("A timing run needs --output, --source-revision and --wheel")
    if not re.fullmatch(r"[0-9a-f]{40}", arguments.source_revision):
        parser.error("The source revision must be a complete lowercase SHA1 identifier")
    if arguments.output.exists() or arguments.output.is_symlink():
        parser.error("The output record must be new")
    if not arguments.wheel.is_file():
        parser.error("The wheel must be an existing file")
    if not 0 <= arguments.busy_limit < 100:
        parser.error("The busy limit must be a percent from 0 to 99")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    record = run(arguments)
    text = json.dumps(record, indent=1, allow_nan=False) + "\n"
    # Each list of numbers goes on one line, as in forward_study.py.
    text = re.sub(r"\[\n\s*(-?[0-9][0-9.eE+-]*(?:,\n\s*-?[0-9][0-9.eE+-]*)*)\n\s*\]",
                  lambda match: "[" + ", ".join(part.strip() for part in match.group(1).split(",")) + "]", text)
    if CC.LOCAL_PATH.search(text):
        raise AssertionError("The record still holds a local path")
    with arguments.output.open("x", encoding="utf-8") as stream:
        stream.write(text)
    print(f"STUDY {'SMOKE ' if arguments.smoke else ''}PASSED, {len(record['cases'])} cases, "
          f"{record['predictions_held']} of {record['predictions_total']} predictions held, wrote {arguments.output}")


if __name__ == "__main__":
    main()
