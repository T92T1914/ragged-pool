"""The two private study operations of COMPLETE_CALL.md and the study script's own logic.

`_admission_study` and `_backward_study` exist for `examples/complete_call_study.py`.
These tests check what they return and what they refuse, and the script's tables,
draws, readings, trace summary and check before timing. The times the operations
return are only checked for shape and sign here, and these tests make no speed claim.
"""
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

import ragged_pool_cuda  # noqa: F401  Loads the operations this file calls through torch.ops.


DTYPES = (torch.float32, torch.float64)
SERIAL, PARALLEL = 0, 1
EXISTING, ADAPTIVE = 0, 1


@pytest.fixture(scope="module", autouse=True)
def declared_environment():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    assert str(torch.__version__) == "2.9.1+cu128", "Use the declared isolated CUDA environment"
    assert torch.version.cuda == "12.8"
    assert torch.cuda.is_available(), "An unavailable CUDA prerequisite is not a skipped pass"
    torch.cuda.set_device(0)


def admission_study(values, logits, offsets, upstream, admission, repeats):
    return torch.ops.ragged_pool_cuda._admission_study.default(
        values, logits, offsets, upstream, admission, repeats)


def backward_study(upstream, values, logits, offsets, kernel, switch_length, repeats):
    return torch.ops.ragged_pool_cuda._backward_study.default(
        upstream, values, logits, offsets, kernel, switch_length, repeats)


def route_backward(upstream, values, logits, offsets, admission, kernel):
    return torch.ops.ragged_pool_cuda._route_backward.default(
        upstream, values, logits, offsets, admission, kernel)


def batch(lengths, width, dtype, seed, scale=6.0):
    generator = torch.Generator().manual_seed(seed)
    count = sum(lengths)
    values = (torch.rand(count, width, generator=generator, dtype=torch.float64) * 2 - 1) * scale
    logits = (torch.rand(count, generator=generator, dtype=torch.float64) * 2 - 1) * scale
    upstream = (torch.rand(len(lengths), width, generator=generator, dtype=torch.float64) * 2 - 1) * scale
    offsets = torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0)
    return values.to(dtype).cuda(), logits.to(dtype).cuda(), offsets.cuda(), upstream.to(dtype).cuda()


def same_bytes(first, second):
    if first.dtype != second.dtype or first.shape != second.shape:
        return False
    integer = torch.int32 if first.dtype == torch.float32 else torch.int64
    return torch.equal(first.contiguous().view(integer), second.contiguous().view(integer))


def row_lanes(width):
    lanes = 1
    while lanes < 32 and lanes < width:
        lanes *= 2
    return lanes


def switch_for_width(width):
    return min(4 * 32, 8 * (32 // row_lanes(width)))


@pytest.mark.parametrize("with_upstream", (False, True))
@pytest.mark.parametrize("admission", (SERIAL, PARALLEL))
@pytest.mark.parametrize("dtype", DTYPES)
def test_admission_study_returns_one_positive_host_time_per_repeat(dtype, admission, with_upstream):
    # 2912 entries, or 2976 with the upstream gradient, give a grid of two blocks on the parallel path.
    values, logits, offsets, upstream = batch([40, 0, 130, 1], 16, dtype, seed=74001)
    times = admission_study(values, logits, offsets, upstream if with_upstream else None, admission, 7)
    assert times.dtype == torch.float64 and times.device.type == "cpu" and times.shape == (7,)
    assert all(math.isfinite(time) and time > 0 for time in times.tolist())


@pytest.mark.parametrize("admission", (SERIAL, PARALLEL))
def test_admission_study_with_no_repeats_still_admits(admission):
    values, logits, offsets, upstream = batch([3, 5], 4, torch.float32, seed=74002)
    assert admission_study(values, logits, offsets, upstream, admission, 0).shape == (0,)
    values[2, 1] = float("nan")
    with pytest.raises(RuntimeError, match="values/logits must be finite"):
        admission_study(values, logits, offsets, upstream, admission, 0)


@pytest.mark.parametrize("admission", (SERIAL, PARALLEL))
def test_admission_study_refuses_what_a_call_refuses(admission):
    values, logits, offsets, upstream = batch([3, 5], 4, torch.float64, seed=74003)
    upstream[1, 3] = float("inf")
    with pytest.raises(RuntimeError, match="grad_output must be finite"):
        admission_study(values, logits, offsets, upstream, admission, 3)
    assert admission_study(values, logits, offsets, None, admission, 3).shape == (3,)
    offsets[1] = 9
    with pytest.raises(RuntimeError, match="offsets must start at zero"):
        admission_study(values, logits, offsets, None, admission, 3)


def test_admission_study_refuses_its_arguments_before_reading_contents():
    values, logits, offsets, upstream = batch([3, 5], 4, torch.float32, seed=74004)
    values[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="admission must be 0"):
        admission_study(values, logits, offsets, upstream, 2, 3)
    with pytest.raises(RuntimeError, match="repeats must be in"):
        admission_study(values, logits, offsets, upstream, SERIAL, 1001)
    with pytest.raises(RuntimeError, match="repeats must be in"):
        admission_study(values, logits, offsets, upstream, SERIAL, -1)
    with pytest.raises(RuntimeError, match="grad_output must have shape"):
        admission_study(values, logits, offsets, upstream[:1], SERIAL, 3)


@pytest.mark.parametrize("kernel", (EXISTING, ADAPTIVE))
@pytest.mark.parametrize("dtype", DTYPES)
def test_backward_study_gives_the_route_gradients_and_a_time_per_launch(dtype, kernel):
    width = 24
    values, logits, offsets, upstream = batch([1, 0, 9, switch_for_width(width) + 3, 200], width,
                                              dtype, seed=74005)
    grad_values, grad_logits, times = backward_study(upstream, values, logits, offsets, kernel,
                                                     switch_for_width(width), 6)
    expected = route_backward(upstream, values, logits, offsets, SERIAL, kernel)
    assert same_bytes(grad_values, expected[0]) and same_bytes(grad_logits, expected[1])
    assert times.dtype == torch.float64 and times.device.type == "cpu" and times.shape == (7,)
    launches, span = times[:6].tolist(), times[6].item()
    assert all(math.isfinite(time) and time > 0 for time in launches)
    assert span >= max(launches)


@pytest.mark.parametrize("switch_length", (0, 4096))
def test_backward_study_accepts_either_end_of_the_switch(switch_length):
    # Switch 0 asks for the block path in every group and 4096 for the warp path. The
    # results cannot show which path ran, only that both ends give float64 results.
    width = 5
    values, logits, offsets, upstream = batch([1, 2, 31, 300], width, torch.float64, seed=74006)
    grad_values, grad_logits, _ = backward_study(upstream, values, logits, offsets, ADAPTIVE,
                                                 switch_length, 0)
    expected = route_backward(upstream, values, logits, offsets, SERIAL, EXISTING)
    torch.testing.assert_close(grad_values, expected[0], rtol=2e-10, atol=2e-12)
    torch.testing.assert_close(grad_logits, expected[1], rtol=2e-10, atol=2e-12)


def test_backward_study_refuses_its_arguments_and_bad_contents():
    values, logits, offsets, upstream = batch([3, 5], 4, torch.float32, seed=74007)
    with pytest.raises(RuntimeError, match="kernel must be"):
        backward_study(upstream, values, logits, offsets, 2, 32, 3)
    with pytest.raises(RuntimeError, match="switch_length must be in"):
        backward_study(upstream, values, logits, offsets, ADAPTIVE, 4097, 3)
    with pytest.raises(RuntimeError, match="repeats must be in"):
        backward_study(upstream, values, logits, offsets, ADAPTIVE, 32, 201)
    upstream[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="grad_output must be finite"):
        backward_study(upstream, values, logits, offsets, ADAPTIVE, 32, 3)


def test_backward_study_of_empty_groups_times_launches_that_do_nothing():
    values = torch.empty(0, 3, device="cuda")
    logits = torch.empty(0, device="cuda")
    offsets = torch.zeros(4, dtype=torch.int64, device="cuda")
    upstream = torch.zeros(3, 3, device="cuda")
    grad_values, grad_logits, times = backward_study(upstream, values, logits, offsets, ADAPTIVE, 32, 4)
    assert grad_values.shape == (0, 3) and grad_logits.shape == (0,) and times.shape == (5,)


STUDY_SOURCE = Path(__file__).resolve().parents[1] / "examples" / "complete_call_study.py"


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("cuda_complete_call_study_tests", STUDY_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_prediction_table_covers_the_fourteen_shapes_of_the_forward_study(study):
    names = {entry[0] for entry in study.FS.CPU_CASES + study.FS.BOUND_CASES}
    assert len(names) == 14
    for table in (study.FORWARD_PREDICTIONS, study.STEP_PREDICTIONS, study.BACKWARD_KERNEL_PREDICTIONS,
                  study.FORWARD_STUDY_DATA_SHA256):
        assert set(table) == names
    for chain, *ranges in study.FORWARD_PREDICTIONS.values():
        assert sorted(chain.split()[0::2]) == ["C", "O", "P"]
        assert all(0 <= low <= high <= 100 for low, high in ranges)
    assert all(sorted(chain.split()[0::2]) == ["C", "O", "P"] for chain in study.STEP_PREDICTIONS.values())
    assert [name for name, chain in study.BACKWARD_KERNEL_PREDICTIONS.items() if chain is None] == ["empty_batch"]


def test_the_draws_are_the_forward_study_data(study):
    cases = study.make_cases(torch.device("cpu"))
    assert [case["data_sha256"] for case in cases] == [study.FORWARD_STUDY_DATA_SHA256[case["name"]] for case in cases]


@pytest.mark.parametrize("p, o, exactly, with_band", (
    (10.0, 10.0, False, True),     # A tie fails the exact reading.
    (10.0, 10.05, True, True),
    (11.0, 10.0, False, True),     # 10 percent above O still passes with the band.
    (11.15, 10.0, False, False),   # O is more than 10 percent below P.
))
def test_both_readings_of_no_slower(study, p, o, exactly, with_band):
    reading = study.default_readings({"P": p, "O": o})
    assert (reading["exactly"], reading["with_band"]) == (exactly, with_band)


@pytest.mark.parametrize("name, p, o, passes", (
    ("balanced", 10.0, 10.0, True),          # A tie passes on a shape that does work.
    ("balanced", 10.05, 10.0, False),        # One twentieth slower fails there.
    ("balanced", 9.95, 10.0, True),          # One twentieth faster passes.
    ("balanced", 9.0, 10.0, True),
    ("empty_groups", 11.0, 10.0, True),      # Exactly 10 percent above O passes on equal work.
    ("empty_groups", 10.95, 10.0, True),
    ("empty_groups", 11.05, 10.0, False),
    ("empty_batch", 9.0, 10.0, True),
    ("empty_batch", 8.95, 10.0, True),       # More than 10 percent faster also passes, since the reading is no slower.
    ("empty_batch", 33.0, 30.0, True),       # 30 and 33 microseconds are whole twentieths, so no float rounding.
    ("empty_batch", 33.05, 30.0, False),
))
def test_the_decided_reading_of_no_slower(study, name, p, o, passes):
    assert study.decided_reading(name, {"P": p, "O": o})["passes"] is passes


def test_the_decided_reading_names_only_the_two_shapes_of_equal_work(study):
    names = {entry[0] for entry in study.FS.CPU_CASES + study.FS.BOUND_CASES}
    assert set(study.EQUAL_WORK_SHAPES) <= names
    assert set(study.EQUAL_WORK_SHAPES) == {
        name for name, (chain, *_) in study.FORWARD_PREDICTIONS.items() if chain.startswith("P ~ O")}


def test_a_trace_summary_names_each_part_of_a_step(study):
    events = [
        {"ph": "X", "cat": "user_annotation", "name": "study step 0", "ts": 100.0, "dur": 50.0},
        {"ph": "X", "cat": "gpu_memset", "name": "Memset (Device)", "ts": 105.0, "dur": 1.0},
        {"ph": "X", "cat": "kernel", "name": "_ZN12_GLOBAL__N_126validate_contents_parallelIfEEvPKT_",
         "ts": 106.0, "dur": 3.0},
        {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pageable)", "ts": 108.0, "dur": 2.0},
        {"ph": "X", "cat": "kernel", "name": "_ZN12_GLOBAL__N_121pool_forward_adaptiveIfEEvPKT_",
         "ts": 120.0, "dur": 10.0},
        {"ph": "X", "cat": "kernel", "name": "_ZN12_GLOBAL__N_122pool_backward_adaptiveIfEEvPKT_",
         "ts": 135.0, "dur": 5.0},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamSynchronize", "ts": 107.0, "dur": 4.0},
        {"ph": "X", "cat": "kernel", "name": "outside the step", "ts": 400.0, "dur": 9.0},
    ]
    summary = study.summarize_trace(events)
    assert summary["cuda_activity"]
    (step,) = summary["steps"]
    assert step["parts"]["memset"] == {"count": 1, "total_us": 1.0}
    assert step["parts"]["parallel check"] == {"count": 1, "total_us": 3.0}
    assert step["parts"]["device to host copy"] == {"count": 1, "total_us": 2.0}
    assert step["parts"]["adaptive forward"]["count"] == 1 and step["parts"]["adaptive backward"]["count"] == 1
    assert step["parts"]["host cudaStreamSynchronize"] == {"count": 1, "total_us": 4.0}
    # The check and the copy overlap by one microsecond, so the device is busy 5 + 10 + 5.
    assert step["device_busy_us"] == 20.0 and step["host_time_between_device_work_us"] == 30.0
    assert study.summarize_trace(events[:1]) == {
        "cuda_activity": False, "note": "The trace holds no CUDA activity, so the study goes on without it."}


def test_timelines_write_one_clean_new_trace_per_route(study, tmp_path):
    # One warmup on a small shape, written to a temporary folder. This tests the export, not the study.
    case = next(case for case in study.make_cases(torch.device("cuda", 0)) if case["name"] == "singletons")
    result = study.timelines(case, {"warmup": 1}, tmp_path / "record.json")
    assert set(result["routes"]) == {"O", "P", "C"}
    for entry in result["routes"].values():
        text = (tmp_path / entry["trace"]).read_text(encoding="utf-8")
        assert "traceName" not in json.loads(text) and not study.LOCAL_PATH.search(text)
        assert entry["cuda_activity"] and len(entry["steps"]) == study.TIMELINE_STEPS
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        entry["trace"] for entry in result["routes"].values())
    with pytest.raises(FileExistsError):
        study.timelines(case, {"warmup": 1}, tmp_path / "record.json")


@pytest.mark.parametrize("name", ("singletons", "skewed"))
def test_the_check_before_timing_passes_on_small_shapes(study, name):
    cases = {case["name"]: case for case in study.make_cases(torch.device("cuda", 0))}
    record, references, _ = study.check_case(cases[name])
    assert record["B1_repeat_identical_bytes"]
    assert set(references) == {"complete_call", "step", "backward_kernel"}
