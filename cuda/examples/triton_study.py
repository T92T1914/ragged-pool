"""Time the Triton forward kernel against both CUDA kernels, the eager composition and its compiled form.

The predictions below were written before anything here was timed. TRITON_KERNEL.md
holds the model behind them and the protocol this script runs. It measures one card in
one machine with one driver, one toolkit and the bounded sizes of the companion, and it
makes no general speed claim.

E is the one thread per group kernel, A the adaptive kernel and T the Triton
kernel. C is the eager composition of the forward study and I the same function
under torch.compile with the Inductor backend. E, A and T all use the parallel
admission check. Every route is checked against float64 math on the CPU before
any timing, and so is the output of every timed block. A failed check stops the run.

The draws, the judging of a chain and the reading of the card's load come from
forward_study.py and complete_call_study.py beside this file, so the fourteen
shapes get the values and logits of both earlier studies.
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
import sys
import time

import torch
import triton

from ragged_pool_cuda import triton_forward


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
# smaller. Each entry is the model's time of the Triton kernel in microseconds, the kernel
# only chain and the complete call chain. No kernel runs for an empty batch.
PREDICTIONS = {
    "empty_batch": (None, None, "E ~ A < T < I < C"),
    "empty_groups": (4.1, "E ~ A ~ T", "E ~ A < T < I < C"),
    "singletons": (10.0, "E ~ A < T", "E ~ A < T < I < C"),
    "many_short": (10.1, "A < T < E", "A < E < T < I < C"),
    "balanced": (9.9, "A ~ T < E", "A < T < E < I < C"),
    "skewed": (42.8, "T < A < E", "T < A < I < C < E"),
    "one_long": (77.2, "T < A < E", "T < A < I < C < E"),
    "wide": (10.9, "A ~ T < E", "A < T < I < E < C"),
    "full_batch_float32": (11.7, "A < T < E", "A < T < E < I < C"),
    "full_batch_float64": (9.1, "A ~ T < E", "A < T < E < I < C"),
    "one_full_group": (283.3, "A < T < E", "A < T < I < C < E"),
    "narrowest_full_batch": (7.5, "A < T < E", "A < E < T < I < C"),
    "skewed_full_batch": (479.3, "A < T < E", "A < I < T < C < E"),
    "widest_singletons": (10.0, "A < T < E", "A < E < T < I < C"),
}
# The shapes whose longest group has 1000 items or more, where the model's own number is judged.
LONG_SHAPES = ("skewed", "one_long", "one_full_group", "skewed_full_batch")
MODEL_BAND = 0.25

ROUTES = ("E", "A", "T", "C", "I")
KERNELS = ("E", "A", "T")
NATIVE_KERNEL = {"E": CC.EXISTING, "A": CC.ADAPTIVE}
HOLD_SIDE = 2048  # one float64 product of this side keeps the card busy for several milliseconds


def compiled_composition():
    """A fresh compiled composition for one case, so no case runs through another's graphs."""
    torch._dynamo.reset()
    return torch.compile(FS.composition, backend="inductor", dynamic=False)


def routes():
    return {"E": CC.route_forward(CC.PARALLEL, CC.EXISTING), "A": CC.route_forward(CC.PARALLEL, CC.ADAPTIVE),
            "T": triton_forward.ragged_pool_triton, "C": FS.composition, "I": compiled_composition()}


class Meter(CC.Nvml):
    """The load reading of complete_call_study.py with the card's SM clock beside it.

    nvidia-smi reads the clock before and after each shape, when no launch is running. On a
    card that lowers its clock between launches those two readings do not show the clock a
    sample ran at. The clock is read before the load, so it is the reading nearest the sample.
    """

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
    """The series of complete_call_study.py with the SM clock in a third list.

    When NVML refuses any of the three readings, all three lists hold -1 at that place.
    """
    clocks = [-1 if reading is None else reading[2] for reading in readings]
    return CC.series(samples, readings, {"sm_clock_mhz": clocks, **extra})


class Hold:
    """Double precision products that keep the stream busy while the host enqueues timed launches.

    _forward_study holds the stream with a spin kernel of its own. Python has no such
    kernel, so ordinary matrix products do the same job here.
    """

    def __init__(self, device):
        self.matrix = torch.ones(HOLD_SIDE, HOLD_SIDE, dtype=torch.float64, device=device)
        self.product = torch.empty_like(self.matrix)
        self.count = 1

    def start(self):
        for _ in range(self.count):
            torch.mm(self.matrix, self.matrix, out=self.product)


def triton_launches(case, repeats, hold):
    """Event pairs around launches of the Triton kernel. Returns the output, the pairs and the span.

    The launch repeats the arguments of _pool_triton in triton_forward.py after one admission.
    """
    values, logits, offsets, _ = case["cuda"]
    output = torch.ops.ragged_pool_cuda._admitted_output.default(values, logits, offsets)
    groups, width = output.shape
    columns, items = triton_forward.block_shape(width)
    launch = triton_forward.ragged_pool_triton_kernel[(groups,)]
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
            launch(values, logits, offsets, output, D=width, COLUMNS=columns, ITEMS=items,
                   SCAN=triton_forward.SCAN_ITEMS, num_warps=triton_forward.WARPS)
            stop.record()
        still_held = not held.query()
        torch.cuda.synchronize()
        if still_held:
            break
        hold.count *= 4  # The card may have waited for the host inside a pair, so run the block again.
    else:
        raise AssertionError("the stream hold ended before the host enqueued the timed launches")
    pairs = [start.elapsed_time(stop) * 1000.0 for start, stop in events]
    return output, pairs, events[0][0].elapsed_time(events[-1][1]) * 1000.0


def native_launches(case, name, repeats):
    """The same event pairs inside _forward_study, with the switch pool uses for this width."""
    values, logits, offsets, _ = case["cuda"]
    output, timing = torch.ops.ragged_pool_cuda._forward_study.default(
        values, logits, offsets, NATIVE_KERNEL[name], FS.switch_for_width(case["width"]), repeats)
    times = [item * 1000.0 for item in timing.tolist()]
    return output, times[:-1], times[-1]


def launches(case, name, repeats, hold):
    return triton_launches(case, repeats, hold) if name == "T" else native_launches(case, name, repeats)


def check_case(case):
    """Compare every route with float64 math on the CPU. Return the record and the reference outputs."""
    values, logits, offsets, upstream = case["cuda"]
    expected = FS.oracle(*case["cpu"][:3])
    outputs, record = {}, {}
    with torch.inference_mode():
        for name, call in routes().items():
            output = call(values, logits, offsets)
            torch.cuda.synchronize()
            CC.oracle_check(case, name, output, expected, upstream)
            outputs[name] = output
            record[f"{name}_largest_difference_from_float64"] = FS.largest_difference(output, expected)
        again = triton_forward.ragged_pool_triton(values, logits, offsets)
    record["T_repeat_identical_bytes"] = FS.same_bytes(outputs["T"], again)
    record["T_A_identical_bytes"] = FS.same_bytes(outputs["T"], outputs["A"])
    record["T_A_largest_difference"] = FS.largest_difference(outputs["T"], outputs["A"])
    record["T_A_largest_ulps"] = FS.ulp_distance(outputs["T"], outputs["A"])
    return record, outputs, expected


def time_complete(case, plan, references, expected, nvml):
    """Synchronize, read the clock, one call in inference mode, synchronize, read the clock."""
    values, logits, offsets, upstream = case["cuda"]
    calls = routes()
    samples = {name: [] for name in ROUTES}
    loads = {name: [] for name in ROUTES}
    identical = {name: True for name in ROUTES}
    with FS.Quiet():
        for name in ROUTES:
            for _ in range(plan["warmup"]):
                calls[name](values, logits, offsets)
        torch.cuda.synchronize()
        for round_index in range(plan["rounds"]):
            for name in FS.rotated(list(ROUTES), round_index):
                call = calls[name]
                output = None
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
    return {name: series(samples[name], loads[name], {"last_output_of_each_round_identical_bytes": identical[name]})
            for name in ROUTES}


def time_kernel(case, plan, references, expected, nvml, hold):
    """One block of launches per kernel and round, each block behind a stream hold."""
    upstream = case["cuda"][3]
    samples = {name: [] for name in KERNELS}
    loads = {name: [] for name in KERNELS}
    blocks = {name: [] for name in KERNELS}
    identical = {name: True for name in KERNELS}
    with FS.Quiet():
        for name in KERNELS:
            launches(case, name, plan["warmup"], hold)
        for round_index in range(plan["rounds"]):
            for name in FS.rotated(list(KERNELS), round_index):
                output, pairs, span = launches(case, name, plan["samples"], hold)
                samples[name].extend(pairs)
                loads[name].append(nvml.read())
                blocks[name].append({"span_us": round(span, 3), "sum_of_pairs_us": round(sum(pairs), 3)})
                identical[name] &= CC.results_match(case, f"{name} kernel", (output,), (references[name],),
                                                    (expected,), (upstream,))
    result = {name: series(samples[name], loads[name], {
        "load_note": "one reading of the load and the SM clock after each block of samples", "blocks": blocks[name],
        "output_of_each_block_identical_bytes": identical[name]}) for name in KERNELS}
    if not case["lengths"]:
        for entry in result.values():
            entry["note"] = "No kernel launches for an empty batch. The event pairs enclose no work."
    return result


def numeric_predictions(entries):
    """The two predictions about the numbers themselves."""
    float64 = max((entry["correctness"]["T_A_largest_difference"] for entry in entries
                   if entry["dtype"] == "float64"), default=0.0)
    ratios = {entry["name"]: round(entry["kernel_only"]["T"]["summary"]["median_us"] / PREDICTIONS[entry["name"]][0], 3)
              for entry in entries if entry["name"] in LONG_SHAPES}
    return [
        {"predicted": "On every float64 shape the largest T and A difference is below 1e-14",
         "measured": float64, "held": float64 < 1e-14},
        {"predicted": "On the four shapes with a group of 1000 items or more the median kernel time of T is within "
                      "25 percent of the model's number",
         "measured_over_model": ratios,
         "held": all(abs(ratio - 1) <= MODEL_BAND for ratio in ratios.values())},
    ]


def byte_checks(entries):
    """What the test suite had already shown before the predictions were committed, so it is not one of them."""
    repeats = all(entry["correctness"]["T_repeat_identical_bytes"]
                  and entry["kernel_only"]["T"]["output_of_each_block_identical_bytes"]
                  and entry["complete_call"]["T"]["last_output_of_each_round_identical_bytes"] for entry in entries)
    differ = [entry["name"] for entry in entries
              if entry["dtype"] == "float32" and not entry["correctness"]["T_A_identical_bytes"]]
    return {"T_repeats_with_identical_bytes_on_every_shape": repeats,
            "float32_shapes_where_T_and_A_differ_in_bytes": differ}


def run(arguments):
    started = time.perf_counter()
    if os.environ.get("RAGGED_POOL_CUDA_ADMISSION", "") not in ("", "parallel"):
        raise SystemExit("T takes its admission check from RAGGED_POOL_CUDA_ADMISSION. Unset it, so all three kernels "
                         "stand behind the parallel check")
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
        "schema": "ragged-pool-cuda triton kernel study 1",
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "date_timezone": "UTC",
        "description": "Kernel only and complete call times of the Triton forward kernel, both CUDA forward kernels, "
                       "the eager composition and the compiled composition on one card. One machine, one driver, one "
                       "toolkit, bounded sizes. No general speed claim.",
        "limits": "One RTX 4090 with unlocked clocks in one Windows machine, torch 2.9.1 with its CUDA 12.8 runtime, "
                  "one Triton build and the sizes N<=4096, 1<=D<=128 and 0<=B<=128. The first call of each kernel and "
                  "each compiled graph compiles it and is not timed. Backward is untimed, and T uses the native one.",
        "smoke": bool(arguments.smoke),
        "source_revision": arguments.source_revision,
        "wheel": {"name": arguments.wheel.name, "sha256": sha256(arguments.wheel.read_bytes()).hexdigest()},
        "identity": identity,
        "environment": {
            "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda, "triton_module": triton.__version__,
            "triton_windows": importlib.metadata.version("triton-windows"),
            "device_count": torch.cuda.device_count(), "device_name": properties.name,
            "capability": f"{properties.major}.{properties.minor}", "sm_count": properties.multi_processor_count,
            "total_memory_bytes": properties.total_memory, "driver": FS.nvidia_smi("name,driver_version"),
            "utilization_before_start_percent": readings, "busy_limit_percent": arguments.busy_limit,
            "device_before_start": reading_lines, "device_state_fields": FS.DEVICE_STATE,
            "conditions": FS.conditions(arguments.busy_limit),
            "load_with_each_sample": "NVML after the second time reading of each complete call and after each block of "
                                     "kernel samples, -1 in all three lists where NVML refused any of them. "
                                     "NVML's utilization is the share of its own recent sampling period, not of the "
                                     "sample. The SM clock in MHz is read first, as NVML's current clock.",
        },
        "protocol": {
            "seed": FS.SEED, **plan, "band": FS.BAND, "tolerances": FS.TOLERANCES,
            "routes": {"E": "parallel check and the one thread per group kernel, through _route_forward",
                       "A": "parallel check and the adaptive kernel, through _route_forward",
                       "T": "ragged_pool_triton, the parallel check and the Triton kernel",
                       "C": "the eager composition of forward_study.py with its one .item() check",
                       "I": "the same function under torch.compile(backend='inductor', dynamic=False), compiled anew "
                            "for each case, its graph breaks included"},
            "complete_call": "torch.cuda.synchronize, perf_counter_ns, one call in inference mode, "
                             "torch.cuda.synchronize, perf_counter_ns",
            "kernel_only": "CUDA event pairs around each launch behind a stream hold. E and A inside _forward_study "
                           "behind its spin kernel, T from Python behind float64 matrix products",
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
    checks = {case["name"]: check_case(case) for case in cases}  # Correctness first, before any timing.
    hold = Hold(device)
    for case in cases:
        correctness, references, expected = checks[case["name"]]
        model_us, kernel_chain, call_chain = PREDICTIONS[case["name"]]
        entry = {"name": case["name"], "B": len(case["lengths"]), "N": sum(case["lengths"]), "D": case["width"],
                 "dtype": case["dtype"], "longest_group": max(case["lengths"], default=0), "lengths": case["lengths"],
                 "data_sha256": case["data_sha256"], "matches_forward_study_data": True, "correctness": correctness,
                 "device_before": FS.nvidia_smi(FS.DEVICE_STATE)}
        complete = time_complete(case, plan, references, expected, nvml)
        kernel = time_kernel(case, plan, references, expected, nvml, hold)
        medians = [{name: item["summary"]["median_us"] for name, item in scope.items()} for scope in (complete, kernel)]
        entry.update({"complete_call": complete, "kernel_only": kernel, "model_kernel_us": model_us,
                      "prediction": {"complete_call": FS.judge(call_chain, medians[0]),
                                     "kernel_only": None if kernel_chain is None else FS.judge(kernel_chain, medians[1])},
                      "device_after": FS.nvidia_smi(FS.DEVICE_STATE)})
        # The card's copies of the inputs must still be the drawn data.
        entry["inputs_unchanged"] = all(torch.equal(on_card.cpu(), drawn) for on_card, drawn in zip(case["cuda"], case["cpu"]))
        if not entry["inputs_unchanged"]:
            raise AssertionError(f"{case['name']} inputs changed on the card")
        record["cases"].append(entry)
    nvml.close()
    record["numeric_predictions"] = numeric_predictions(record["cases"])
    record["byte_checks"] = byte_checks(record["cases"])
    judged = [item for case in record["cases"] for item in case["prediction"].values() if item is not None]
    judged += record["numeric_predictions"]
    record["predictions_held"] = sum(item["held"] for item in judged)
    record["predictions_total"] = len(judged)
    record["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    return record


def main():
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON record path")
    parser.add_argument("--source-revision", required=True, help="Commit the wheel was built from")
    parser.add_argument("--wheel", type=Path, required=True, help="The installed wheel file, checked against the library")
    parser.add_argument("--smoke", action="store_true", help="Few samples, to check the script, not a study record")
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
